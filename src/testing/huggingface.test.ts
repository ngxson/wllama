import { test, expect } from 'vitest';
import { getHFModelSource } from '../huggingface';
import { hookNetwork } from './network-hook';

const REPO = 'ggml-org/models';
const API_RE = /huggingface\.co\/api\/models\//;

test.sequential(
  'getHFModelSource skips the API call when file is given',
  async () => {
    const net = hookNetwork();
    // the HF API is unreachable: offline, an outage or a 429
    net.on({ url: API_RE }).fail();

    const source = await getHFModelSource({
      repo: REPO,
      file: 'tinyllamas/stories260K.gguf',
    });
    expect(source.url).toBe(
      `https://huggingface.co/${REPO}/resolve/main/tinyllamas/stories260K.gguf`
    );
    expect(net.requests).toEqual([]);
  }
);

test.sequential(
  'getHFModelSource skips the API call when file and mmprojFile are given',
  async () => {
    const net = hookNetwork();
    net.on({ url: API_RE }).fail();

    const source = await getHFModelSource({
      repo: REPO,
      file: 'tinyllamas/stories260K.gguf',
      mmprojFile: 'tinyllamas/mmproj.gguf',
    });
    expect(source.url).toBe(
      `https://huggingface.co/${REPO}/resolve/main/tinyllamas/stories260K.gguf`
    );
    expect(source.mmprojUrl).toBe(
      `https://huggingface.co/${REPO}/resolve/main/tinyllamas/mmproj.gguf`
    );
    expect(net.requests).toEqual([]);
  }
);

test.sequential(
  'getHFModelSource still queries the API for quant',
  async () => {
    const net = hookNetwork();
    net.on({ url: API_RE }).handle(() =>
      Response.json([
        { type: 'file', path: 'model-Q4_K_M.gguf', size: 1, oid: 'a' },
        { type: 'file', path: 'model-Q8_0.gguf', size: 1, oid: 'b' },
        { type: 'file', path: 'mmproj-Q8_0.gguf', size: 1, oid: 'c' },
      ])
    );

    const source = await getHFModelSource({ repo: REPO, quant: 'Q8_0' });
    expect(source.url).toBe(
      `https://huggingface.co/${REPO}/resolve/main/model-Q8_0.gguf`
    );
    expect(source.mmprojUrl).toBeUndefined();
    expect(net.requests.length).toBe(1);
  }
);

test.sequential(
  'getHFModelSource queries the API for mmprojQuant even when file is given',
  async () => {
    const net = hookNetwork();
    net.on({ url: API_RE }).handle(() =>
      Response.json([
        { type: 'file', path: 'model.gguf', size: 1, oid: 'a' },
        { type: 'file', path: 'mmproj-Q4_K_M.gguf', size: 1, oid: 'b' },
        { type: 'file', path: 'mmproj-Q8_0.gguf', size: 1, oid: 'c' },
      ])
    );

    const source = await getHFModelSource({
      repo: REPO,
      file: 'model.gguf',
      mmprojQuant: 'Q8_0',
    });
    expect(source.url).toBe(
      `https://huggingface.co/${REPO}/resolve/main/model.gguf`
    );
    expect(source.mmprojUrl).toBe(
      `https://huggingface.co/${REPO}/resolve/main/mmproj-Q8_0.gguf`
    );
    expect(net.requests.length).toBe(1);
  }
);

test.sequential(
  'getHFModelSource selects a default mmproj for an empty mmprojQuant',
  async () => {
    const net = hookNetwork();
    net.on({ url: API_RE }).handle(() =>
      Response.json([
        { type: 'file', path: 'model.gguf', size: 1, oid: 'a' },
        { type: 'file', path: 'mmproj-Q4_K_M.gguf', size: 1, oid: 'b' },
      ])
    );

    const source = await getHFModelSource({
      repo: REPO,
      file: 'model.gguf',
      mmprojQuant: '',
    });
    expect(source.mmprojUrl).toBe(
      `https://huggingface.co/${REPO}/resolve/main/mmproj-Q4_K_M.gguf`
    );
    expect(net.requests.length).toBe(1);
  }
);

test.sequential('getHFModelSource keeps the token in the URL', async () => {
  const net = hookNetwork();
  net.on({ url: API_RE }).fail();

  const source = await getHFModelSource({
    repo: REPO,
    file: 'tinyllamas/stories260K.gguf',
    hfToken: 'hf_token',
  });
  expect(source.url).toBe(
    `https://huggingface.co/${REPO}/resolve/main/tinyllamas/stories260K.gguf?token=hf_token`
  );
  expect(net.requests).toEqual([]);
});
