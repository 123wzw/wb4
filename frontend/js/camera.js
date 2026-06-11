class Camera {
    constructor(canvas) {
        this.canvas = canvas;
        this.mode = 'orbit';
        
        this.position = vec3.fromValues(0, 2, 5);
        this.target = vec3.fromValues(0, 0, 0);
        this.up = vec3.fromValues(0, 1, 0);
        
        this.fov = 45 * Math.PI / 180;
        this.aspect = canvas.width / canvas.height;
        this.near = 0.1;
        this.far = 1000;
        
        this.orbitDistance = 5;
        this.theta = 0;
        this.phi = Math.PI / 4;
        this.minDistance = 0.5;
        this.maxDistance = 100;
        
        this.fpYaw = 0;
        this.fpPitch = 0;
        this.moveSpeed = 5;
        this.mouseSensitivity = 0.002;
        
        this.viewMatrix = mat4.create();
        this.projectionMatrix = mat4.create();
        
        this.isDragging = false;
        this.lastMouseX = 0;
        this.lastMouseY = 0;
        
        this.keys = {};
        
        this.initEvents();
        this.update();
    }
    
    initEvents() {
        this.canvas.addEventListener('mousedown', (e) => this.onMouseDown(e));
        document.addEventListener('mousemove', (e) => this.onMouseMove(e));
        document.addEventListener('mouseup', (e) => this.onMouseUp(e));
        this.canvas.addEventListener('wheel', (e) => this.onWheel(e));
        
        document.addEventListener('keydown', (e) => this.onKeyDown(e));
        document.addEventListener('keyup', (e) => this.onKeyUp(e));
        
        this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    }
    
    onMouseDown(e) {
        if (e.button === 0 || e.button === 2) {
            this.isDragging = true;
            this.lastMouseX = e.clientX;
            this.lastMouseY = e.clientY;
        }
    }
    
    onMouseMove(e) {
        if (!this.isDragging) return;
        
        const dx = e.clientX - this.lastMouseX;
        const dy = e.clientY - this.lastMouseY;
        
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
        
        if (this.mode === 'orbit') {
            this.theta -= dx * 0.005;
            this.phi -= dy * 0.005;
            this.phi = Math.max(0.01, Math.min(Math.PI - 0.01, this.phi));
        } else if (this.mode === 'fps') {
            this.fpYaw -= dx * this.mouseSensitivity;
            this.fpPitch -= dy * this.mouseSensitivity;
            this.fpPitch = Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, this.fpPitch));
        }
    }
    
    onMouseUp(e) {
        if (e.button === 0 || e.button === 2) {
            this.isDragging = false;
        }
    }
    
    onWheel(e) {
        e.preventDefault();
        
        if (this.mode === 'orbit') {
            const scale = e.deltaY > 0 ? 1.1 : 0.9;
            this.orbitDistance *= scale;
            this.orbitDistance = Math.max(this.minDistance, Math.min(this.maxDistance, this.orbitDistance));
        }
    }
    
    onKeyDown(e) {
        this.keys[e.code] = true;
        
        if (e.code === 'KeyV') {
            this.toggleMode();
        }
    }
    
    onKeyUp(e) {
        this.keys[e.code] = false;
    }
    
    toggleMode() {
        this.mode = this.mode === 'orbit' ? 'fps' : 'orbit';
        
        if (this.mode === 'fps') {
            this.fpYaw = this.theta + Math.PI / 2;
            this.fpPitch = -this.phi + Math.PI / 2;
        }
    }
    
    setMode(mode) {
        if (this.mode === mode) return;
        this.toggleMode();
    }
    
    update(dt = 0.016) {
        if (this.mode === 'orbit') {
            this.updateOrbit();
        } else if (this.mode === 'fps') {
            this.updateFPS(dt);
        }
        
        this.updateViewMatrix();
        this.updateProjectionMatrix();
    }
    
    updateOrbit() {
        const sinPhi = Math.sin(this.phi);
        const cosPhi = Math.cos(this.phi);
        const sinTheta = Math.sin(this.theta);
        const cosTheta = Math.cos(this.theta);
        
        this.position = vec3.fromValues(
            this.target[0] + this.orbitDistance * sinPhi * cosTheta,
            this.target[1] + this.orbitDistance * cosPhi,
            this.target[2] + this.orbitDistance * sinPhi * sinTheta
        );
        
        vec3.subtract(this.up, this.position, this.target);
        vec3.normalize(this.up, this.up);
        const right = vec3.create();
        vec3.cross(right, vec3.fromValues(0, 1, 0), this.up);
        vec3.normalize(right, right);
        vec3.cross(this.up, this.up, right);
        vec3.normalize(this.up, this.up);
    }
    
    updateFPS(dt) {
        const forward = vec3.fromValues(
            Math.sin(this.fpYaw) * Math.cos(this.fpPitch),
            Math.sin(this.fpPitch),
            Math.cos(this.fpYaw) * Math.cos(this.fpPitch)
        );
        vec3.normalize(forward, forward);
        
        const right = vec3.create();
        vec3.cross(right, forward, vec3.fromValues(0, 1, 0));
        vec3.normalize(right, right);
        
        const up = vec3.create();
        vec3.cross(up, right, forward);
        vec3.normalize(up, up);
        
        const move = vec3.create();
        
        if (this.keys['KeyW']) vec3.add(move, move, forward);
        if (this.keys['KeyS']) vec3.subtract(move, move, forward);
        if (this.keys['KeyA']) vec3.subtract(move, move, right);
        if (this.keys['KeyD']) vec3.add(move, move, right);
        if (this.keys['Space']) vec3.add(move, move, up);
        if (this.keys['ShiftLeft']) vec3.subtract(move, move, up);
        
        const len = vec3.length(move);
        if (len > 0) {
            vec3.scale(move, move, this.moveSpeed * dt / len);
            vec3.add(this.position, this.position, move);
        }
        
        const lookAt = vec3.create();
        vec3.add(lookAt, this.position, forward);
        vec3.copy(this.target, lookAt);
        vec3.copy(this.up, up);
    }
    
    updateViewMatrix() {
        mat4.lookAt(this.viewMatrix, this.position, this.target, vec3.fromValues(0, 1, 0));
    }
    
    updateProjectionMatrix() {
        this.aspect = this.canvas.width / this.canvas.height;
        mat4.perspective(this.projectionMatrix, this.fov, this.aspect, this.near, this.far);
    }
    
    getViewMatrix() {
        return this.viewMatrix;
    }
    
    getProjectionMatrix() {
        return this.projectionMatrix;
    }
    
    getPosition() {
        return this.position;
    }
    
    setTarget(target) {
        vec3.copy(this.target, target);
        if (this.mode === 'orbit') {
            const dir = vec3.create();
            vec3.subtract(dir, this.position, target);
            this.orbitDistance = vec3.length(dir);
            this.theta = Math.atan2(dir[2], dir[0]);
            this.phi = Math.acos(dir[1] / this.orbitDistance);
        }
    }
    
    setPosition(position) {
        vec3.copy(this.position, position);
        if (this.mode === 'orbit') {
            const dir = vec3.create();
            vec3.subtract(dir, position, this.target);
            this.orbitDistance = vec3.length(dir);
            this.theta = Math.atan2(dir[2], dir[0]);
            this.phi = Math.acos(dir[1] / this.orbitDistance);
        }
    }
    
    resize(width, height) {
        this.canvas.width = width;
        this.canvas.height = height;
        this.aspect = width / height;
        this.updateProjectionMatrix();
    }
    
    getFrontVector() {
        const forward = vec3.create();
        vec3.subtract(forward, this.target, this.position);
        vec3.normalize(forward, forward);
        return forward;
    }
    
    getRightVector() {
        const forward = this.getFrontVector();
        const right = vec3.create();
        vec3.cross(right, forward, vec3.fromValues(0, 1, 0));
        vec3.normalize(right, right);
        return right;
    }
    
    getUpVector() {
        const forward = this.getFrontVector();
        const right = this.getRightVector();
        const up = vec3.create();
        vec3.cross(up, right, forward);
        vec3.normalize(up, up);
        return up;
    }
}
