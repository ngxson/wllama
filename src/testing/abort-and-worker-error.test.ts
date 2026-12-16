import { afterEach, describe, expect, test, vi } from 'vitest';
import CacheManager from '../cache-manager';
import { getHFFileSHA256 } from '../huggingface';
import { Model, ModelManager } from '../model-manager';
import type { StorageBackend } from '../storage';
import { ProxyToWorker } from '../worker';

function createMemoryStorage(): {
  backend: StorageBackend;
  files: Map<string, Uint8Array>;
} {
  const files = new Map<string, Uint8Array>();
  const backend: StorageBackend = {
    isSupported: () => true,
    async read(key) {
      const data = files.get(key);
      return data ? new Blob([data]) : null;
    },
    async write(key, stream) {
      const reader = stream.getReader();
      const chunks: Uint8Array[] = [];
      let total = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const bytes = new Uint8Array(value);
        chunks.push(bytes);
        total += bytes.byteLength;
      }
      const merged = new Uint8Array(total);
      let pos = 0;
      for (const c of chunks) {
        merged.set(c, pos);
        pos += c.byteLength;
      }
      files.set(key, merged);
    },
    async getSize(key) {
      return files.get(key)?.byteLength ?? -1;
    },
    async list() {
      return Array.from(files.entries()).map(([key, data]) => ({
        key,
        size: data.byteLength,
      }));
    },
    async delete(key) {
      files.delete(key);
    },
  };
  return { backend, files };
}

function makeAbortError(): DOMException {
  return new DOMException('Aborted', 'AbortError');
}

describe('AbortSignal forwarding across download stages', () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  test('getHFFileSHA256 rejects when signal is already aborted', async () => {
    const controller = new AbortController();
    controller.abort(makeAbortError());
    const fetchSpy = vi.fn();
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    await expect(
      getHFFileSHA256(
        'https://huggingface.co/org/repo/resolve/main/model.gguf',
        {},
        controller.signal
      )
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  test('getHFFileSHA256 forwards signal and rethrows abort instead of returning undefined', async () => {
    const controller = new AbortController();
    let seenSignal: AbortSignal | undefined;
    globalThis.fetch = (async (
      _input: RequestInfo | URL,
      init?: RequestInit
    ) => {
      seenSignal = init?.signal ?? undefined;
      controller.abort(makeAbortError());
      throw makeAbortError();
    }) as typeof fetch;

    await expect(
      getHFFileSHA256(
        'https://huggingface.co/org/repo/resolve/main/model.gguf',
        { Authorization: 'Bearer tok' },
        controller.signal
      )
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(seenSignal).toBe(controller.signal);
  });

  test('Model.refresh forwards signal and headers to HEAD size probe', async () => {
    const controller = new AbortController();
    const calls: Array<{
      method?: string;
      signal?: AbortSignal | null;
      auth?: string;
    }> = [];
    globalThis.fetch = (async (
      _input: RequestInfo | URL,
      init?: RequestInit
    ) => {
      const headers = new Headers(init?.headers);
      calls.push({
        method: init?.method,
        signal: init?.signal,
        auth: headers.get('authorization') ?? undefined,
      });
      controller.abort(makeAbortError());
      throw makeAbortError();
    }) as typeof fetch;

    const { backend } = createMemoryStorage();
    const mm = new ModelManager({ cacheManager: new CacheManager([backend]) });
    const model = new Model(
      mm,
      'https://example.com/model.gguf',
      undefined,
      []
    );

    await expect(
      model.refresh({
        headers: { Authorization: 'Bearer secret' },
        signal: controller.signal,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });

    expect(calls).toEqual([
      {
        method: 'HEAD',
        signal: controller.signal,
        auth: 'Bearer secret',
      },
    ]);
  });

  test('CacheManager.download stops before committing metadata if aborted after stream write', async () => {
    const controller = new AbortController();
    const { backend, files } = createMemoryStorage();
    const origWrite = backend.write.bind(backend);
    backend.write = async (key, stream, hint, offset) => {
      await origWrite(key, stream, hint, offset);
      controller.abort(makeAbortError());
    };

    globalThis.fetch = (async () =>
      new Response(new Uint8Array([1, 2, 3, 4]), {
        status: 200,
        headers: { 'content-length': '4' },
      })) as typeof fetch;

    const cm = new CacheManager([backend]);
    await expect(
      cm.download('https://example.com/model.gguf', {
        signal: controller.signal,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });

    const metadataKeys = Array.from(files.keys()).filter((k) =>
      k.startsWith('__metadata__')
    );
    expect(metadataKeys).toEqual([]);
  });

  test('CacheManager.download removes the partial metadata if aborted while writing the final metadata', async () => {
    const url = 'https://example.com/model.gguf';
    const controller = new AbortController();
    const { backend, files } = createMemoryStorage();
    const cm = new CacheManager([backend]);
    const metadataKey = `__metadata__${await cm.getNameFromURL(url)}`;
    const deleted: string[] = [];
    const origDelete = backend.delete.bind(backend);
    backend.delete = async (key) => {
      deleted.push(key);
      await origDelete(key);
    };
    const origWrite = backend.write.bind(backend);
    backend.write = async (key, stream, hint, offset) => {
      await origWrite(key, stream, hint, offset);
      if (key === metadataKey) controller.abort(makeAbortError());
    };

    globalThis.fetch = (async () =>
      new Response(new Uint8Array([1, 2, 3, 4]), {
        status: 200,
        headers: { 'content-length': '4' },
      })) as typeof fetch;

    await cm.download(url, { signal: controller.signal });

    expect(controller.signal.aborted).toBe(true);
    expect(files.has(metadataKey)).toBe(true);
    expect(deleted.some((k) => k.includes('__partial__'))).toBe(true);
  });
});

describe('ProxyToWorker failure settlement', () => {
  test('signal.abort terminates worker, settles pending tasks even if logger throws, and fails subsequent tasks', async () => {
    const terminate = vi.fn();
    const postMessage = vi.fn();
    const logger = {
      debug: vi.fn(),
      log: vi.fn(),
      warn: vi.fn(),
      error: vi.fn(() => {
        throw new Error('logger failure');
      }),
    };

    const proxy = new ProxyToWorker(
      { wasmPath: '/fake.wasm', compat: false },
      1,
      false,
      logger
    );
    proxy.worker = {
      postMessage,
      terminate,
    } as unknown as Worker;

    const pending = proxy.wllamaStart();
    (proxy as unknown as { onRecvMsg: (e: MessageEvent) => void }).onRecvMsg(
      new MessageEvent('message', {
        data: {
          verb: 'signal.abort',
          args: ['abort', 'out of memory', 'frame1|frame2', null],
        },
      })
    );

    await expect(pending).rejects.toThrow('(ABORT) out of memory');
    expect(terminate).toHaveBeenCalledTimes(1);
    expect(proxy.worker).toBeUndefined();

    // Subsequent calls must fail fast with the recorded error.
    await expect(proxy.wllamaStart()).rejects.toThrow('(ABORT) out of memory');
  });

  test('a JS exception rejects pending tasks but keeps the worker', async () => {
    const terminate = vi.fn();
    const logger = {
      debug: vi.fn(),
      log: vi.fn(),
      warn: vi.fn(),
      error: vi.fn(),
    };
    const proxy = new ProxyToWorker(
      { wasmPath: '/fake.wasm', compat: false },
      1,
      false,
      logger
    );
    proxy.worker = { postMessage: vi.fn(), terminate } as unknown as Worker;
    const recv = (data: any) =>
      (proxy as unknown as { onRecvMsg: (e: MessageEvent) => void }).onRecvMsg(
        new MessageEvent('message', { data })
      );

    const pending = proxy.wllamaStart();
    recv({
      verb: 'signal.abort',
      args: ['exception', 'bad input', 'stack', null],
    });
    await expect(pending).rejects.toThrow('bad input');
    expect(terminate).not.toHaveBeenCalled();

    const next = proxy.wllamaStart();
    recv({ callbackId: proxy.taskId - 1, result: '{"success":true}' });
    await expect(next).resolves.toEqual({ success: true });
  });
});
