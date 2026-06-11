class LightController {
    constructor(renderer, camera) {
        this.renderer = renderer;
        this.camera = camera;
        this.lights = [];
        this.selectedLightId = null;
        this.nextLightId = 1;
        this.ws = null;
        this.dragMode = false;
        this.dragging = false;
        this.dragLightId = null;
        
        this.wsReconnectAttempts = 0;
        this.wsMaxReconnect = 5;
        this.wsReconnectDelay = 1000;
        this.wsUrl = 'ws://localhost:8444';
        
        this.onLightsChanged = null;
        this.onSHUpdate = null;
        
        this.setupEventListeners();
    }
    
    setupEventListeners() {
        document.getElementById('addLightBtn').addEventListener('click', () => this.addLight());
        document.getElementById('removeLightBtn').addEventListener('click', () => this.removeSelectedLight());
        
        document.getElementById('lightPosX').addEventListener('change', (e) => this.onLightPosChanged());
        document.getElementById('lightPosY').addEventListener('change', (e) => this.onLightPosChanged());
        document.getElementById('lightPosZ').addEventListener('change', (e) => this.onLightPosChanged());
        
        document.getElementById('lightColorPicker').addEventListener('input', (e) => {
            document.getElementById('lightColorHex').textContent = e.target.value;
            this.onLightColorChanged();
        });
        
        document.getElementById('lightIntensitySlider').addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            document.getElementById('lightIntensityValue').textContent = val.toFixed(2);
            this.onLightIntensityChanged(val);
        });
        
        document.getElementById('lightDragToggle').addEventListener('click', (e) => {
            const toggle = e.currentTarget;
            toggle.classList.toggle('active');
            this.dragMode = toggle.classList.contains('active');
        });
        
        document.getElementById('wsConnectBtn').addEventListener('click', () => {
            this.wsUrl = document.getElementById('wsUrlInput').value;
            this.connectWebSocket(this.wsUrl);
        });
        
        const canvas = this.renderer.canvas;
        canvas.addEventListener('mousedown', (e) => this.onMouseDown(e));
        canvas.addEventListener('mousemove', (e) => this.onMouseMove(e));
        canvas.addEventListener('mouseup', (e) => this.onMouseUp(e));
    }
    
    addLight(pos, color, intensity) {
        const position = pos || [0, 3, 0];
        const lightColor = color || [1, 1, 1];
        const lightIntensity = intensity || 1.0;
        
        const id = this.nextLightId++;
        const light = {
            id,
            position: { x: position[0], y: position[1], z: position[2] },
            color: { r: lightColor[0], g: lightColor[1], b: lightColor[2] },
            intensity: lightIntensity,
            enabled: true
        };
        
        this.lights.push(light);
        this.selectedLightId = id;
        
        this.updateLightListUI();
        this.selectLightUI(id);
        
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                type: 'light_add',
                x: position[0], y: position[1], z: position[2],
                r: lightColor[0], g: lightColor[1], b: lightColor[2],
                intensity: lightIntensity
            }));
        }
        
        this.renderLightMarkers();
        
        if (this.onLightsChanged) this.onLightsChanged(this.lights);
        
        return id;
    }
    
    removeSelectedLight() {
        if (this.selectedLightId === null) return;
        
        const id = this.selectedLightId;
        this.lights = this.lights.filter(l => l.id !== id);
        
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({ type: 'light_remove', id }));
        }
        
        this.selectedLightId = this.lights.length > 0 ? this.lights[0].id : null;
        this.updateLightListUI();
        this.renderLightMarkers();
        
        if (this.onLightsChanged) this.onLightsChanged(this.lights);
    }
    
    selectLightUI(id) {
        const light = this.lights.find(l => l.id === id);
        if (!light) return;
        
        this.selectedLightId = id;
        
        document.getElementById('lightEditControls').style.display = 'block';
        document.getElementById('lightColorControls').style.display = 'block';
        document.getElementById('lightIntensityControls').style.display = 'block';
        document.getElementById('lightDragControls').style.display = 'block';
        
        document.getElementById('lightPosX').value = light.position.x;
        document.getElementById('lightPosY').value = light.position.y;
        document.getElementById('lightPosZ').value = light.position.z;
        
        const hexColor = this.rgbToHex(light.color.r, light.color.g, light.color.b);
        document.getElementById('lightColorPicker').value = hexColor;
        document.getElementById('lightColorHex').textContent = hexColor;
        
        document.getElementById('lightIntensitySlider').value = light.intensity;
        document.getElementById('lightIntensityValue').textContent = light.intensity.toFixed(2);
        
        this.updateLightListUI();
    }
    
    updateLightListUI() {
        const list = document.getElementById('lightList');
        list.innerHTML = '';
        
        this.lights.forEach(light => {
            const item = document.createElement('div');
            item.style.cssText = `
                padding: 4px 8px; margin: 2px 0; border-radius: 3px; cursor: pointer;
                font-size: 11px; display: flex; align-items: center; gap: 6px;
                background: ${light.id === this.selectedLightId ? '#2a2a4e' : '#1a1a2e'};
                border: 1px solid ${light.id === this.selectedLightId ? '#4a4a8e' : '#333'};
            `;
            
            const colorDot = document.createElement('span');
            colorDot.style.cssText = `
                width: 10px; height: 10px; border-radius: 50%; display: inline-block;
                background: rgb(${Math.round(light.color.r*255)},${Math.round(light.color.g*255)},${Math.round(light.color.b*255)});
            `;
            
            const label = document.createElement('span');
            label.textContent = `Light ${light.id} (${light.position.x.toFixed(1)}, ${light.position.y.toFixed(1)}, ${light.position.z.toFixed(1)})`;
            
            item.appendChild(colorDot);
            item.appendChild(label);
            
            item.addEventListener('click', () => this.selectLightUI(light.id));
            list.appendChild(item);
        });
    }
    
    onLightPosChanged() {
        const light = this.lights.find(l => l.id === this.selectedLightId);
        if (!light) return;
        
        light.position.x = parseFloat(document.getElementById('lightPosX').value) || 0;
        light.position.y = parseFloat(document.getElementById('lightPosY').value) || 0;
        light.position.z = parseFloat(document.getElementById('lightPosZ').value) || 0;
        
        this.sendLightMove(light);
        this.updateLightListUI();
        this.renderLightMarkers();
    }
    
    onLightColorChanged() {
        const light = this.lights.find(l => l.id === this.selectedLightId);
        if (!light) return;
        
        const hex = document.getElementById('lightColorPicker').value;
        const rgb = this.hexToRgb(hex);
        light.color = rgb;
        
        this.updateLightListUI();
        this.renderLightMarkers();
    }
    
    onLightIntensityChanged(val) {
        const light = this.lights.find(l => l.id === this.selectedLightId);
        if (!light) return;
        
        light.intensity = val;
        this.renderLightMarkers();
    }
    
    sendLightMove(light) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({
                type: 'light_move',
                id: light.id,
                x: light.position.x,
                y: light.position.y,
                z: light.position.z
            }));
        }
    }
    
    connectWebSocket(url) {
        if (this.ws) {
            this.ws.close();
        }
        
        this.wsUrl = url;
        document.getElementById('wsStatus').textContent = '连接中...';
        document.getElementById('wsStatus').style.color = '#ffaa00';
        
        try {
            this.ws = new WebSocket(url);
            this.ws.binaryType = 'arraybuffer';
            
            this.ws.onopen = () => {
                document.getElementById('wsStatus').textContent = '已连接';
                document.getElementById('wsStatus').style.color = '#00ff88';
                this.wsReconnectAttempts = 0;
                console.log('Light control WebSocket connected');
            };
            
            this.ws.onclose = () => {
                document.getElementById('wsStatus').textContent = '已断开';
                document.getElementById('wsStatus').style.color = '#ff4444';
                
                if (this.wsReconnectAttempts < this.wsMaxReconnect) {
                    this.wsReconnectAttempts++;
                    const delay = this.wsReconnectDelay * Math.pow(2, this.wsReconnectAttempts - 1);
                    console.log(`WebSocket reconnecting in ${delay}ms (attempt ${this.wsReconnectAttempts})`);
                    setTimeout(() => this.connectWebSocket(this.wsUrl), delay);
                }
            };
            
            this.ws.onerror = (err) => {
                document.getElementById('wsStatus').textContent = '连接失败';
                document.getElementById('wsStatus').style.color = '#ff4444';
            };
            
            this.ws.onmessage = (event) => {
                try {
                    const msg = JSON.parse(event.data);
                    this.handleWSMessage(msg);
                } catch (e) {
                    if (event.data instanceof ArrayBuffer) {
                        this.handleWSBinary(event.data);
                    }
                }
            };
            
        } catch (e) {
            document.getElementById('wsStatus').textContent = '连接错误';
            document.getElementById('wsStatus').style.color = '#ff4444';
        }
    }
    
    handleWSMessage(msg) {
        switch (msg.type) {
            case 'sh_update':
                console.log('SH update received for light', msg.light_id);
                if (this.onSHUpdate) this.onSHUpdate(msg);
                break;
            case 'animation_frame':
                break;
            case 'light_list':
                if (msg.lights) {
                    this.lights = msg.lights.map(l => ({
                        id: l.id,
                        position: { x: l.x, y: l.y, z: l.z },
                        color: { r: l.r, g: l.g, b: l.b },
                        intensity: l.intensity,
                        enabled: true
                    }));
                    this.updateLightListUI();
                    this.renderLightMarkers();
                }
                break;
        }
    }
    
    handleWSBinary(data) {
        const view = new DataView(data);
        const magic = view.getUint32(0, true);
        if (magic === 0x53484C46) {
            console.log('Received SH volume binary update');
        }
    }
    
    renderLightMarkers() {
        if (this.renderer.setPointLights) {
            this.renderer.setPointLights(this.lights.map(l => ({
                position: [l.position.x, l.position.y, l.position.z],
                color: [l.color.r, l.color.g, l.color.b],
                intensity: l.intensity
            })));
        }
    }
    
    onMouseDown(e) {
        if (!this.dragMode || this.selectedLightId === null) return;
        
        const light = this.lights.find(l => l.id === this.selectedLightId);
        if (!light) return;
        
        const rect = this.renderer.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        
        this.dragging = true;
        this.dragLightId = this.selectedLightId;
        
        e.preventDefault();
    }
    
    onMouseMove(e) {
        if (!this.dragging || this.dragLightId === null) return;
        
        const light = this.lights.find(l => l.id === this.dragLightId);
        if (!light) return;
        
        const rect = this.renderer.canvas.getBoundingClientRect();
        const dx = (e.movementX || 0) * 0.02;
        const dy = -(e.movementY || 0) * 0.02;
        
        light.position.x += dx;
        light.position.y += dy;
        
        document.getElementById('lightPosX').value = light.position.x.toFixed(1);
        document.getElementById('lightPosY').value = light.position.y.toFixed(1);
        
        this.sendLightMove(light);
        this.updateLightListUI();
        this.renderLightMarkers();
    }
    
    onMouseUp(e) {
        if (this.dragging) {
            this.dragging = false;
            this.dragLightId = null;
        }
    }
    
    rgbToHex(r, g, b) {
        const toHex = (v) => {
            const h = Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16);
            return h.length === 1 ? '0' + h : h;
        };
        return '#' + toHex(r) + toHex(g) + toHex(b);
    }
    
    hexToRgb(hex) {
        const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
        return result ? {
            r: parseInt(result[1], 16) / 255,
            g: parseInt(result[2], 16) / 255,
            b: parseInt(result[3], 16) / 255
        } : { r: 1, g: 1, b: 1 };
    }
}
