class SHStreamReceiver {
    constructor(renderer) {
        this.renderer = renderer;
        this.header = null;
        this.receivedBytes = 0;
        this.receivedVoxels = 0;
        this.totalBytes = 0;
        this.isReceiving = false;
        this.onProgress = null;
        this.onComplete = null;
        this.onError = null;
        
        this.chunks = [];
        this.headerSize = 0;
        
        this.MAGIC = 0x53484C46;
        this.VERSION = 1;
        
        this.abortController = null;
        
        this.maxRetries = 5;
        this.retryDelay = 2000;
        this.retryCount = 0;
        this.lastChunkTime = 0;
        this.chunkTimeout = 30000;
        this.timeoutChecker = null;
        
        this.resumeOffset = 0;
    }
    
    async fetchSHVolume(url) {
        this.isReceiving = true;
        this.retryCount = 0;
        
        return this._fetchWithRetry(url);
    }
    
    async _fetchWithRetry(url) {
        this.receivedBytes = this.resumeOffset;
        this.chunks = [];
        this.abortController = new AbortController();
        this.lastChunkTime = Date.now();
        
        try {
            const headers = {};
            if (this.resumeOffset > 0 && this.header) {
                headers['Range'] = `bytes=${this.resumeOffset}-`;
            }
            
            const response = await fetch(url, {
                signal: this.abortController.signal,
                headers
            });
            
            if (!response.ok && response.status !== 206) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            if (response.status === 206 && this.header) {
                console.log('Resuming download from byte', this.resumeOffset);
            } else {
                this.header = null;
                this.receivedVoxels = 0;
                this.resumeOffset = 0;
            }
            
            this.totalBytes = parseInt(response.headers.get('Content-Length') || '0', 10);
            if (response.status === 206 && this.totalBytes > 0) {
                const rangeHeader = response.headers.get('Content-Range');
                if (rangeHeader) {
                    const match = rangeHeader.match(/\/(\d+)$/);
                    if (match) {
                        this.totalBytes = parseInt(match[1], 10);
                    }
                }
            }
            
            const reader = response.body.getReader();
            
            let headerParsed = this.header !== null;
            let buffer = new Uint8Array(0);
            
            this._startTimeoutChecker();
            
            while (true) {
                const { done, value } = await reader.read();
                
                this.lastChunkTime = Date.now();
                
                if (done) {
                    this._stopTimeoutChecker();
                    break;
                }
                
                const newBuffer = new Uint8Array(buffer.length + value.length);
                newBuffer.set(buffer);
                newBuffer.set(value, buffer.length);
                buffer = newBuffer;
                
                this.receivedBytes += value.length;
                
                if (!headerParsed && buffer.length >= 56) {
                    this.parseHeader(buffer.slice(0, 56));
                    headerParsed = true;
                    this.headerSize = 56;
                    
                    this.renderer.initSHVolume(
                        this.header.res_x,
                        this.header.res_y,
                        this.header.res_z,
                        [this.header.min_x, this.header.min_y, this.header.min_z],
                        [this.header.max_x, this.header.max_y, this.header.max_z]
                    );
                }
                
                if (headerParsed) {
                    const dataOffset = this.headerSize;
                    const dataSize = this.header.total_coeffs * 12;
                    
                    const availableData = buffer.length - dataOffset;
                    
                    if (availableData > 0) {
                        const processed = this.processDataChunk(
                            buffer.slice(dataOffset, Math.min(buffer.length, dataOffset + dataSize))
                        );
                        
                        const remaining = new Uint8Array(buffer.length - dataOffset - processed);
                        remaining.set(buffer.slice(dataOffset + processed));
                        buffer = remaining;
                    }
                }
                
                this.resumeOffset = this.receivedBytes;
                
                if (this.onProgress) {
                    const progress = this.totalBytes > 0 ? this.receivedBytes / this.totalBytes : 0;
                    this.onProgress(progress, this.receivedBytes, this.totalBytes);
                }
            }
            
            this._stopTimeoutChecker();
            this.isReceiving = false;
            
            if (this.onComplete) {
                this.onComplete();
            }
            
            return true;
            
        } catch (error) {
            this._stopTimeoutChecker();
            
            if (error.name === 'AbortError') {
                console.log('Stream aborted');
                this.isReceiving = false;
                return false;
            }
            
            console.warn(`Stream error (attempt ${this.retryCount + 1}/${this.maxRetries}):`, error.message);
            
            if (this.retryCount < this.maxRetries) {
                this.retryCount++;
                console.log(`Retrying in ${this.retryDelay}ms...`);
                
                await new Promise(resolve => setTimeout(resolve, this.retryDelay));
                this.retryDelay = Math.min(this.retryDelay * 2, 30000);
                
                return this._fetchWithRetry(url);
            }
            
            this.isReceiving = false;
            console.error('Max retries exceeded, giving up');
            if (this.onError) {
                this.onError(error);
            }
            
            return false;
        }
    }
    
    _startTimeoutChecker() {
        this._stopTimeoutChecker();
        
        this.timeoutChecker = setInterval(() => {
            if (!this.isReceiving) {
                this._stopTimeoutChecker();
                return;
            }
            
            const elapsed = Date.now() - this.lastChunkTime;
            if (elapsed > this.chunkTimeout) {
                console.warn(`No data for ${elapsed}ms, triggering retry...`);
                if (this.abortController) {
                    this.abortController.abort();
                }
            }
        }, 2000);
    }
    
    _stopTimeoutChecker() {
        if (this.timeoutChecker) {
            clearInterval(this.timeoutChecker);
            this.timeoutChecker = null;
        }
    }
    
    async fetchSHVolumeViaWS(url) {
        return new Promise((resolve, reject) => {
            this.isReceiving = true;
            this.receivedBytes = 0;
            this.header = null;
            
            const ws = new WebSocket(url);
            ws.binaryType = 'arraybuffer';
            
            let headerParsed = false;
            let buffer = new Uint8Array(0);
            
            ws.onopen = () => {
                console.log('WebSocket connected');
            };
            
            ws.onmessage = (event) => {
                const data = new Uint8Array(event.data);
                
                const newBuffer = new Uint8Array(buffer.length + data.length);
                newBuffer.set(buffer);
                newBuffer.set(data, buffer.length);
                buffer = newBuffer;
                
                this.receivedBytes += data.length;
                
                if (!headerParsed && buffer.length >= 56) {
                    this.parseHeader(buffer.slice(0, 56));
                    headerParsed = true;
                    this.headerSize = 56;
                    
                    this.renderer.initSHVolume(
                        this.header.res_x,
                        this.header.res_y,
                        this.header.res_z,
                        [this.header.min_x, this.header.min_y, this.header.min_z],
                        [this.header.max_x, this.header.max_y, this.header.max_z]
                    );
                }
                
                if (headerParsed) {
                    const dataOffset = this.headerSize;
                    const dataSize = this.header.total_coeffs * 12;
                    
                    const availableData = buffer.length - dataOffset;
                    
                    if (availableData > 0) {
                        const processed = this.processDataChunk(
                            buffer.slice(dataOffset, Math.min(buffer.length, dataOffset + dataSize))
                        );
                        
                        const remaining = new Uint8Array(buffer.length - dataOffset - processed);
                        remaining.set(buffer.slice(dataOffset + processed));
                        buffer = remaining;
                    }
                }
                
                if (this.onProgress) {
                    const progress = this.totalBytes > 0 ? this.receivedBytes / this.totalBytes : 0;
                    this.onProgress(progress, this.receivedBytes, this.totalBytes);
                }
            };
            
            ws.onclose = () => {
                this.isReceiving = false;
                if (this.onComplete) {
                    this.onComplete();
                }
                resolve(true);
            };
            
            ws.onerror = (error) => {
                this.isReceiving = false;
                if (this.onError) {
                    this.onError(error);
                }
                reject(error);
            };
        });
    }
    
    parseHeader(data) {
        const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
        
        const magic = view.getUint32(0, true);
        if (magic !== this.MAGIC) {
            throw new Error(`Invalid magic number: 0x${magic.toString(16)}`);
        }
        
        const version = view.getUint32(4, true);
        if (version !== this.VERSION) {
            throw new Error(`Unsupported version: ${version}`);
        }
        
        const order = view.getUint32(8, true);
        const res_x = view.getUint32(12, true);
        const res_y = view.getUint32(16, true);
        const res_z = view.getUint32(20, true);
        
        const min_x = view.getFloat32(24, true);
        const min_y = view.getFloat32(28, true);
        const min_z = view.getFloat32(32, true);
        
        const max_x = view.getFloat32(36, true);
        const max_y = view.getFloat32(40, true);
        const max_z = view.getFloat32(44, true);
        
        const total_coeffs_high = view.getUint32(48, true);
        const total_coeffs_low = view.getUint32(52, true);
        const total_coeffs = total_coeffs_low + total_coeffs_high * 0x100000000;
        
        this.header = {
            magic,
            version,
            order,
            res_x,
            res_y,
            res_z,
            min_x, min_y, min_z,
            max_x, max_y, max_z,
            total_coeffs
        };
        
        console.log('SH Volume Header:', this.header);
        
        this.totalBytes = 56 + total_coeffs * 12;
        
        return this.header;
    }
    
    processDataChunk(data) {
        if (!this.header) return 0;
        
        const coeffSize = 12;
        const totalVoxels = this.header.res_x * this.header.res_y * this.header.res_z;
        const shBands = this.header.order * this.header.order;
        
        const voxelsInChunk = Math.floor(data.length / (shBands * coeffSize));
        
        if (voxelsInChunk === 0) return 0;
        
        const processedBytes = voxelsInChunk * shBands * coeffSize;
        
        for (let i = 0; i < voxelsInChunk; i++) {
            const voxelIndex = this.receivedVoxels + i;
            
            if (voxelIndex >= totalVoxels) break;
            
            const z = Math.floor(voxelIndex / (this.header.res_x * this.header.res_y));
            const y = Math.floor((voxelIndex % (this.header.res_x * this.header.res_y)) / this.header.res_x);
            const x = voxelIndex % this.header.res_x;
            
            const coeffs = new Float32Array(shBands * 3);
            
            for (let band = 0; band < shBands; band++) {
                const offset = (i * shBands + band) * 12;
                const view = new DataView(data.buffer, data.byteOffset + offset, 12);
                
                coeffs[band * 3] = view.getFloat32(0, true);
                coeffs[band * 3 + 1] = view.getFloat32(4, true);
                coeffs[band * 3 + 2] = view.getFloat32(8, true);
            }
            
            this.renderer.updateSHVoxel(x, y, z, coeffs);
        }
        
        this.receivedVoxels += voxelsInChunk;
        
        return processedBytes;
    }
    
    parseSHFile(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            
            reader.onload = (e) => {
                try {
                    const data = new Uint8Array(e.target.result);
                    
                    this.parseHeader(data.slice(0, 56));
                    
                    this.renderer.initSHVolume(
                        this.header.res_x,
                        this.header.res_y,
                        this.header.res_z,
                        [this.header.min_x, this.header.min_y, this.header.min_z],
                        [this.header.max_x, this.header.max_y, this.header.max_z]
                    );
                    
                    const coeffData = data.slice(56);
                    this.parseAllCoeffs(coeffData);
                    
                    resolve(this.header);
                } catch (error) {
                    reject(error);
                }
            };
            
            reader.onerror = reject;
            reader.readAsArrayBuffer(file);
        });
    }
    
    parseAllCoeffs(data) {
        if (!this.header) return;
        
        const shBands = this.header.order * this.header.order;
        const totalVoxels = this.header.res_x * this.header.res_y * this.header.res_z;
        
        const allCoeffs = new Float32Array(totalVoxels * shBands * 3);
        
        const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
        
        for (let i = 0; i < totalVoxels; i++) {
            for (let band = 0; band < shBands; band++) {
                const offset = (i * shBands + band) * 12;
                allCoeffs[(i * shBands + band) * 3] = view.getFloat32(offset, true);
                allCoeffs[(i * shBands + band) * 3 + 1] = view.getFloat32(offset + 4, true);
                allCoeffs[(i * shBands + band) * 3 + 2] = view.getFloat32(offset + 8, true);
            }
        }
        
        this.renderer.setSHVolumeData(allCoeffs);
    }
    
    cancel() {
        if (this.abortController) {
            this.abortController.abort();
        }
    }
    
    getHeader() {
        return this.header;
    }
    
    getProgress() {
        if (this.totalBytes === 0) return 0;
        return this.receivedBytes / this.totalBytes;
    }
}
