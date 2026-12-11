import CacheManager, {
  type CacheEntryMetadata,
  type CacheEntry,
  type DownloadOptions,
} from './cache-manager';
import { isString, isValidGgufFile, sumArr } from './utils';
import { WllamaError, type WllamaLogger } from './wllama';

const DEFAULT_PARALLEL_DOWNLOADS = 3;

export interface ModelSource {
  /**
   * URL to the GGUF file. If the model is splitted, pass the URL to the first shard. Mmproj file should also be provided via this array if you want to use multimodal.
   */
  url: string;
  mmprojUrl?: string;
  draftUrl?: string; // speculative decoding draft model
  loraUrls?: string[];
}

/**
 * Callback function to track download progress
 */
export type DownloadProgressCallback = (opts: {
  /**
   * Number of bytes loaded (sum of all shards)
   */
  loaded: number;
  /**
   * Total number of bytes (sum of all shards)
   */
  total: number;
}) => any;

/**
 * Status of the model validation
 */
export enum ModelValidationStatus {
  VALID = 'valid',
  INVALID = 'invalid',
  DELETED = 'deleted',
}

/**
 * Parameters for ModelManager constructor
 */
export interface ModelManagerParams {
  cacheManager?: CacheManager;
  logger?: WllamaLogger;
  /**
   * Number of parallel downloads
   *
   * Default: 3
   */
  parallelDownloads?: number | undefined;
  /**
   * Allow offline mode
   *
   * Default: false
   */
  allowOffline?: boolean | undefined;
}

/**
 * Model class
 *
 * One model can have multiple shards, each shard is a GGUF file.
 */
export class Model {
  private modelManager: ModelManager;
  constructor(
    modelManager: ModelManager,
    url: string,
    mmprojUrl?: string,
    savedFiles?: CacheEntry[],
    sidecars: {
      draftUrl?: string | undefined;
      loraUrls?: string[] | undefined;
    } = {}
  ) {
    this.modelManager = modelManager;
    this.url = url;
    this.mmprojUrl = mmprojUrl;
    this.draftUrl = sidecars.draftUrl;
    this.loraUrls = sidecars.loraUrls ?? [];
    if (savedFiles) {
      // this file is already in cache
      this.files = this.getAllFiles(savedFiles);
      this.size = sumArr(this.files.map((f) => f.metadata.originalSize));
    } else {
      // this file is not in cache, we are about to download it
      this.files = [];
      this.size = 0;
    }
  }
  /**
   * URL to the GGUF file (in case it contains multiple shards, the URL should point to the first shard)
   *
   * This URL will be used to identify the model in the cache. There can't be 2 models with the same URL.
   */
  url: string;
  /**
   * URL to mmproj file, if exists
   */
  mmprojUrl?: string | undefined;
  draftUrl?: string | undefined;
  loraUrls: string[];
  /**
   * Size in bytes (total size of all shards).
   *
   * A value of -1 means the model is deleted from the cache. You must call `ModelManager.downloadModel` to re-download the model.
   */
  size: number;
  /**
   * List of all files in the cache: the shards in order, then mmproj, draft and LoRA adapters (in the order of loraUrls, it gives their ids)
   */
  files: CacheEntry[];
  /**
   * Open and get a list of all shards as Blobs
   */
  async open(): Promise<Blob[]> {
    if (this.size === -1) {
      throw new WllamaError(
        `Model is deleted from the cache; Call ModelManager.downloadModel to re-download the model`,
        'load_error'
      );
    }
    const blobs: Blob[] = [];
    for (const file of this.files) {
      const blob = await this.modelManager.cacheManager.open(file.name);
      if (!blob) {
        throw new Error(
          `Failed to open file ${file.name}; Hint: the model may be invalid, please refresh it`
        );
      }
      blobs.push(blob);
    }
    return blobs;
  }
  /**
   * Validate the model files.
   *
   * If the model is invalid, the model manager will not be able to use it. You must call `refresh` to re-download the model.
   *
   * Cases that model is invalid:
   * - The model is deleted from the cache
   * - The model files are missing (or the download is interrupted)
   */
  validate(): ModelValidationStatus {
    const nbFiles = this.getAllUrls().length;
    if (this.size === -1) {
      return ModelValidationStatus.DELETED;
    }
    if (this.size < 16 || this.files.length !== nbFiles) {
      return ModelValidationStatus.INVALID;
    }
    for (const file of this.files) {
      if (!file.metadata || file.metadata.originalSize !== file.size) {
        return ModelValidationStatus.INVALID;
      }
    }
    return ModelValidationStatus.VALID;
  }
  /**
   * In case the model is invalid, call this function to re-download the model
   */
  async refresh(options: DownloadOptions = {}): Promise<void> {
    const urls = this.getAllUrls();
    const works = urls.map((url, index) => ({
      url,
      index,
    }));
    this.modelManager.logger.debug('Downloading model files:', urls);
    const nParallel =
      this.modelManager.params.parallelDownloads ?? DEFAULT_PARALLEL_DOWNLOADS;
    const totalSize = await this.getTotalDownloadSize(urls, options);
    const loadedSize: number[] = [];
    const worker = async () => {
      while (works.length > 0) {
        const w = works.shift();
        if (!w) break;
        await this.modelManager.cacheManager.download(w.url, {
          ...options,
          metadataAdditional: {
            originalURL: w.url,
            mmprojURL: this.mmprojUrl,
            draftURL: this.draftUrl,
            loraURLs: this.loraUrls.length ? this.loraUrls : undefined,
          } satisfies Partial<CacheEntryMetadata>,
          progressCallback: ({ loaded }) => {
            loadedSize[w.index] = loaded;
            options.progressCallback?.({
              loaded: sumArr(loadedSize),
              total: totalSize,
            });
          },
        });
      }
    };
    const promises: Promise<void>[] = [];
    for (let i = 0; i < nParallel; i++) {
      promises.push(worker());
      loadedSize.push(0);
    }
    await Promise.all(promises);
    this.files = this.getAllFiles(await this.modelManager.cacheManager.list());
    if (this.files.length !== urls.length) {
      throw new Error(`Model file not found after download: ${this.url}`);
    }
    this.size = this.files.reduce((acc, f) => acc + f.metadata.originalSize, 0);
  }
  /**
   * Remove the model from the cache
   */
  async remove(): Promise<void> {
    this.files = this.getAllFiles(await this.modelManager.cacheManager.list());
    await this.modelManager.cacheManager.deleteMany(
      (f) => !!this.files.find((file) => file.name === f.name)
    );
    this.size = -1;
  }

  /**
   * URLs of all files of this model (shards + mmproj + draft + LoRA adapters), without duplicates
   */
  private getAllUrls(): string[] {
    const urls = [...ModelManager.parseModelUrl(this.url)];
    if (this.mmprojUrl) {
      urls.push(this.mmprojUrl);
    }
    if (this.draftUrl) {
      urls.push(this.draftUrl);
    }
    urls.push(...this.loraUrls);
    return [...new Set(urls)];
  }

  private getAllFiles(savedFiles: CacheEntry[]): CacheEntry[] {
    const allFiles: CacheEntry[] = [];
    for (const url of this.getAllUrls()) {
      const file = savedFiles.find((f) => f.metadata.originalURL === url);
      if (!file) {
        continue;
      }
      allFiles.push(file);
    }
    return allFiles;
  }

  private async getTotalDownloadSize(
    urls: string[],
    options: DownloadOptions = {}
  ): Promise<number> {
    options.signal?.throwIfAborted();
    const responses = await Promise.all(
      urls.map((url) =>
        fetch(url, {
          method: 'HEAD',
          ...(options.headers ? { headers: options.headers } : {}),
          ...(options.signal ? { signal: options.signal } : {}),
        })
      )
    );
    const sizes = responses.map((res) =>
      Number(res.headers.get('content-length') || '0')
    );
    return sumArr(sizes);
  }
}

export class ModelManager {
  // The CacheManager singleton, can be accessed by user
  public cacheManager: CacheManager;

  public params: ModelManagerParams;
  public logger: WllamaLogger;

  constructor(params: ModelManagerParams = {}) {
    this.cacheManager = params.cacheManager || new CacheManager();
    this.params = params;
    this.logger = params.logger || console;
  }

  /**
   * Parses a model URL and returns an array of URLs based on the following patterns:
   * - If the input URL is an array, it returns the array itself.
   * - If the input URL is a string in the `gguf-split` format, it returns an array containing the URL of each shard in ascending order.
   * - Otherwise, it returns an array containing the input URL as a single element array.
   * @param modelUrl URL or list of URLs
   */
  static parseModelUrl(modelUrl: string | string[]): string[] {
    if (Array.isArray(modelUrl)) {
      return modelUrl;
    }
    const urlPartsRegex = /-(\d{5})-of-(\d{5})\.gguf(?:\?.*)?$/;
    const queryMatch = modelUrl.match(/\.gguf(\?.*)?$/);
    const queryParams = queryMatch?.[1] ?? '';
    const matches = modelUrl.match(urlPartsRegex);
    if (!matches) {
      return [modelUrl];
    }
    const baseURL = modelUrl.replace(urlPartsRegex, '');
    const total = matches[2];
    const paddedShardIds = Array.from({ length: Number(total) }, (_, index) =>
      (index + 1).toString().padStart(5, '0')
    );
    return paddedShardIds.map(
      (current) => `${baseURL}-${current}-of-${total}.gguf${queryParams}`
    );
  }

  /**
   * Get all models in the cache
   */
  async getModels(opts: { includeInvalid?: boolean } = {}): Promise<Model[]> {
    const cachedFiles = await this.cacheManager.list();
    let models: Model[] = [];
    for (const file of cachedFiles) {
      // no metadata means no URL to map back to (i.e. interrupted download)
      if (!file.metadata.originalURL) continue;
      const shards = ModelManager.parseModelUrl(file.metadata.originalURL);
      const mmprojUrl = file.metadata.mmprojURL;
      const isFirstShard =
        shards.length === 1 || shards[0] === file.metadata.originalURL;
      // the files of a model all have its metadata, so the draft and the adapters are not models of their own
      const isSidecar =
        file.metadata.originalURL === file.metadata.draftURL ||
        !!file.metadata.loraURLs?.includes(file.metadata.originalURL);
      if (isFirstShard && !isSidecar) {
        models.push(
          new Model(this, file.metadata.originalURL, mmprojUrl, cachedFiles, {
            draftUrl: file.metadata.draftURL,
            loraUrls: file.metadata.loraURLs,
          })
        );
      }
    }
    if (!opts.includeInvalid) {
      models = models.filter(
        (m) => m.validate() === ModelValidationStatus.VALID
      );
    }
    return models;
  }

  /**
   * Download a model from the given URL.
   *
   * The URL must end with `.gguf`
   */
  async downloadModel(
    sourceOrURL: ModelSource | string,
    options: DownloadOptions = {}
  ): Promise<Model> {
    const source: ModelSource = isString(sourceOrURL)
      ? { url: sourceOrURL as string }
      : (sourceOrURL as ModelSource);
    if (!isValidGgufFile(source.url)) {
      throw new WllamaError(
        `Invalid model URL: ${source.url}; URL must ends with ".gguf"`,
        'download_error'
      );
    }
    const model = new Model(this, source.url, source.mmprojUrl, undefined, {
      draftUrl: source.draftUrl,
      loraUrls: source.loraUrls,
    });
    const validity = model.validate();
    if (validity !== ModelValidationStatus.VALID) {
      await model.refresh(options);
    }
    return model;
  }

  /**
   * Get a model from the cache or download it if it's not available.
   */
  async getModelOrDownload(
    source: ModelSource,
    options: DownloadOptions = {}
  ): Promise<Model> {
    const models = await this.getModels();
    const sameList = (a: string[], b: string[]) =>
      a.length === b.length && a.every((u, i) => u === b[i]);
    const model = models.find(
      (m) =>
        m.url === source.url &&
        m.mmprojUrl === source.mmprojUrl &&
        m.draftUrl === source.draftUrl &&
        sameList(m.loraUrls, source.loraUrls ?? [])
    );
    if (model) {
      options.progressCallback?.({ loaded: model.size, total: model.size });
      return model;
    }
    return this.downloadModel(source, options);
  }

  /**
   * Remove all models from the cache
   */
  async clear(): Promise<void> {
    await this.cacheManager.clear();
  }
}
