class AnimationPanel {
    constructor(canvas, camera, renderer) {
        this.canvas = canvas;
        this.camera = camera;
        this.renderer = renderer;

        this.waypoints = [];
        this.isPlaying = false;
        this.isPaused = false;
        this.currentTime = 0.0;
        this.duration = 10.0;
        this.loop = false;
        this.uniformSpeed = true;

        this.exportWidth = 1920;
        this.exportHeight = 1080;
        this.exportFPS = 30;
        this.exportCodec = 'libx264';
        this.exportCRF = 18;
        this.exportBitrate = 0;

        this.animationFrameId = null;
        this.lastFrameTime = 0;
        this.playbackSpeed = 1.0;

        this.selectedWaypointIndex = -1;
        this.isDraggingWaypoint = false;
        this.dragTimeline = false;

        this.onWaypointsChanged = null;
        this.onExportRequested = null;
        this.onFrameRendered = null;

        this.initUI();
        this.initTimeline();
        this.initDefaultWaypoints();
    }

    initUI() {
        this.panel = document.getElementById('animationPanel');
        if (!this.panel) return;

        this.timelineCanvas = document.getElementById('animationTimeline');
        this.timelineCtx = this.timelineCanvas.getContext('2d');

        this.playBtn = document.getElementById('animPlayBtn');
        this.pauseBtn = document.getElementById('animPauseBtn');
        this.stopBtn = document.getElementById('animStopBtn');
        this.addWaypointBtn = document.getElementById('animAddWaypointBtn');
        this.removeWaypointBtn = document.getElementById('animRemoveWaypointBtn');
        this.exportBtn = document.getElementById('animExportBtn');

        this.timeSlider = document.getElementById('animTimeSlider');
        this.timeDisplay = document.getElementById('animTimeDisplay');
        this.durationInput = document.getElementById('animDuration');
        this.loopToggle = document.getElementById('animLoopToggle');
        this.uniformSpeedToggle = document.getElementById('animUniformSpeedToggle');
        this.speedSlider = document.getElementById('animSpeedSlider');
        this.speedValue = document.getElementById('animSpeedValue');

        this.waypointList = document.getElementById('animWaypointList');

        this.exportWidthInput = document.getElementById('animExportWidth');
        this.exportHeightInput = document.getElementById('animExportHeight');
        this.exportFPSInput = document.getElementById('animExportFPS');
        this.exportCodecSelect = document.getElementById('animExportCodec');
        this.exportCRFSlider = document.getElementById('animExportCRF');
        this.exportCRFValue = document.getElementById('animExportCRFValue');
        this.exportBitrateInput = document.getElementById('animExportBitrate');

        this.waypointPosX = document.getElementById('animWPPosX');
        this.waypointPosY = document.getElementById('animWPPosY');
        this.waypointPosZ = document.getElementById('animWPPosZ');
        this.waypointTargetX = document.getElementById('animWPTargetX');
        this.waypointTargetY = document.getElementById('animWPTargetY');
        this.waypointTargetZ = document.getElementById('animWPTargetZ');
        this.waypointTimestamp = document.getElementById('animWPTimestamp');
        this.waypointFov = document.getElementById('animWPFov');

        this.bindEvents();
    }

    bindEvents() {
        if (this.playBtn) this.playBtn.addEventListener('click', () => this.play());
        if (this.pauseBtn) this.pauseBtn.addEventListener('click', () => this.pause());
        if (this.stopBtn) this.stopBtn.addEventListener('click', () => this.stop());
        if (this.addWaypointBtn) this.addWaypointBtn.addEventListener('click', () => this.addWaypointAtCamera());
        if (this.removeWaypointBtn) this.removeWaypointBtn.addEventListener('click', () => this.removeSelectedWaypoint());
        if (this.exportBtn) this.exportBtn.addEventListener('click', () => this.requestExport());

        if (this.timeSlider) {
            this.timeSlider.addEventListener('input', (e) => {
                this.currentTime = parseFloat(e.target.value);
                this.previewAtTime(this.currentTime);
            });
        }

        if (this.durationInput) {
            this.durationInput.addEventListener('change', (e) => {
                this.duration = Math.max(1, parseFloat(e.target.value) || 10);
                if (this.timeSlider) this.timeSlider.max = this.duration;
            });
        }

        if (this.loopToggle) {
            this.loopToggle.addEventListener('click', () => {
                this.loopToggle.classList.toggle('active');
                this.loop = this.loopToggle.classList.contains('active');
            });
        }

        if (this.uniformSpeedToggle) {
            this.uniformSpeedToggle.addEventListener('click', () => {
                this.uniformSpeedToggle.classList.toggle('active');
                this.uniformSpeed = this.uniformSpeedToggle.classList.contains('active');
            });
            if (this.uniformSpeed) this.uniformSpeedToggle.classList.add('active');
        }

        if (this.speedSlider) {
            this.speedSlider.addEventListener('input', (e) => {
                this.playbackSpeed = parseFloat(e.target.value);
                if (this.speedValue) this.speedValue.textContent = this.playbackSpeed.toFixed(1) + 'x';
            });
        }

        if (this.exportCRFSlider) {
            this.exportCRFSlider.addEventListener('input', (e) => {
                this.exportCRF = parseInt(e.target.value);
                if (this.exportCRFValue) this.exportCRFValue.textContent = this.exportCRF;
            });
        }

        const wpInputs = [
            this.waypointPosX, this.waypointPosY, this.waypointPosZ,
            this.waypointTargetX, this.waypointTargetY, this.waypointTargetZ,
            this.waypointTimestamp, this.waypointFov
        ];

        wpInputs.forEach(input => {
            if (input) {
                input.addEventListener('change', () => this.updateWaypointFromInputs());
            }
        });

        if (this.timelineCanvas) {
            this.timelineCanvas.addEventListener('mousedown', (e) => this.onTimelineMouseDown(e));
            this.timelineCanvas.addEventListener('mousemove', (e) => this.onTimelineMouseMove(e));
            document.addEventListener('mouseup', () => this.onTimelineMouseUp());
        }

        if (this.exportCodecSelect) {
            this.exportCodecSelect.addEventListener('change', (e) => {
                this.exportCodec = e.target.value;
            });
        }
    }

    initTimeline() {
        if (!this.timelineCanvas) return;
        this.resizeTimeline();
        window.addEventListener('resize', () => this.resizeTimeline());
    }

    resizeTimeline() {
        if (!this.timelineCanvas) return;
        const rect = this.timelineCanvas.parentElement.getBoundingClientRect();
        this.timelineCanvas.width = rect.width;
        this.timelineCanvas.height = 60;
        this.drawTimeline();
    }

    initDefaultWaypoints() {
        const pos = this.camera ? Array.from(this.camera.position) : [0, 2, 5];
        const target = this.camera ? Array.from(this.camera.target) : [0, 0, 0];

        this.waypoints = [
            {
                position: { x: pos[0], y: pos[1], z: pos[2] },
                target: { x: target[0], y: target[1], z: target[2] },
                up: { x: 0, y: 1, z: 0 },
                timestamp: 0.0,
                fov: 60
            },
            {
                position: { x: pos[0] + 3, y: pos[1] + 1, z: pos[2] - 3 },
                target: { x: target[0], y: target[1], z: target[2] },
                up: { x: 0, y: 1, z: 0 },
                timestamp: this.duration * 0.5,
                fov: 60
            },
            {
                position: { x: pos[0] - 2, y: pos[1], z: pos[2] + 2 },
                target: { x: target[0], y: target[1], z: target[2] },
                up: { x: 0, y: 1, z: 0 },
                timestamp: this.duration,
                fov: 60
            }
        ];

        this.updateWaypointList();
        this.drawTimeline();
    }

    play() {
        if (this.isPaused) {
            this.isPaused = false;
            this.isPlaying = true;
            this.lastFrameTime = performance.now();
            this.animate();
            return;
        }

        this.isPlaying = true;
        this.isPaused = false;
        this.lastFrameTime = performance.now();
        this.animate();
    }

    pause() {
        if (this.isPlaying) {
            this.isPaused = true;
            this.isPlaying = false;
            if (this.animationFrameId) {
                cancelAnimationFrame(this.animationFrameId);
                this.animationFrameId = null;
            }
        }
    }

    stop() {
        this.isPlaying = false;
        this.isPaused = false;
        this.currentTime = 0.0;
        if (this.animationFrameId) {
            cancelAnimationFrame(this.animationFrameId);
            this.animationFrameId = null;
        }
        if (this.timeSlider) this.timeSlider.value = 0;
        if (this.timeDisplay) this.timeDisplay.textContent = '0.00s';
        this.drawTimeline();
    }

    animate() {
        if (!this.isPlaying) return;

        const now = performance.now();
        const dt = (now - this.lastFrameTime) / 1000.0 * this.playbackSpeed;
        this.lastFrameTime = now;

        this.currentTime += dt;

        if (this.currentTime >= this.duration) {
            if (this.loop) {
                this.currentTime = this.currentTime % this.duration;
            } else {
                this.currentTime = this.duration;
                this.isPlaying = false;
            }
        }

        this.previewAtTime(this.currentTime);

        if (this.timeSlider) this.timeSlider.value = this.currentTime;
        if (this.timeDisplay) this.timeDisplay.textContent = this.currentTime.toFixed(2) + 's';
        this.drawTimeline();

        if (this.isPlaying) {
            this.animationFrameId = requestAnimationFrame(() => this.animate());
        }
    }

    previewAtTime(t) {
        if (!this.camera || this.waypoints.length < 2) return;

        const cam = this.interpolateCamera(t);
        this.camera.setPosition([cam.position.x, cam.position.y, cam.position.z]);
        this.camera.setTarget([cam.target.x, cam.target.y, cam.target.z]);
        this.camera.fov = cam.fov * Math.PI / 180;
        this.camera.update();
    }

    interpolateCamera(t) {
        const sorted = [...this.waypoints].sort((a, b) => a.timestamp - b.timestamp);

        if (t <= sorted[0].timestamp) return sorted[0];
        if (t >= sorted[sorted.length - 1].timestamp) return sorted[sorted.length - 1];

        let seg = 0;
        for (let i = 0; i < sorted.length - 1; i++) {
            if (t >= sorted[i].timestamp && t <= sorted[i + 1].timestamp) {
                seg = i;
                break;
            }
        }

        const wp0 = sorted[seg];
        const wp1 = sorted[seg + 1];
        const segDur = wp1.timestamp - wp0.timestamp;
        const localT = segDur > 0 ? (t - wp0.timestamp) / segDur : 0;

        const getWP = (idx) => {
            if (this.loop) return sorted[((idx % sorted.length) + sorted.length) % sorted.length];
            return sorted[Math.max(0, Math.min(idx, sorted.length - 1))];
        };

        const p0 = getWP(seg - 1).position;
        const p1 = wp0.position;
        const p2 = wp1.position;
        const p3 = getWP(seg + 2).position;

        const pos = this.catmullRom(p0, p1, p2, p3, localT);

        const tgt0 = wp0.target;
        const tgt1 = wp1.target;
        const target = {
            x: tgt0.x + (tgt1.x - tgt0.x) * localT,
            y: tgt0.y + (tgt1.y - tgt0.y) * localT,
            z: tgt0.z + (tgt1.z - tgt0.z) * localT
        };

        const fov = wp0.fov + (wp1.fov - wp0.fov) * localT;

        return { position: pos, target, up: wp0.up, fov };
    }

    catmullRom(p0, p1, p2, p3, t) {
        const t2 = t * t;
        const t3 = t2 * t;

        const m0x = (p2.x - p0.x) * 0.5;
        const m0y = (p2.y - p0.y) * 0.5;
        const m0z = (p2.z - p0.z) * 0.5;
        const m1x = (p3.x - p1.x) * 0.5;
        const m1y = (p3.y - p1.y) * 0.5;
        const m1z = (p3.z - p1.z) * 0.5;

        const ax = 2 * p1.x - 2 * p2.x + m0x + m1x;
        const ay = 2 * p1.y - 2 * p2.y + m0y + m1y;
        const az = 2 * p1.z - 2 * p2.z + m0z + m1z;
        const bx = -3 * p1.x + 3 * p2.x - 2 * m0x - m1x;
        const by = -3 * p1.y + 3 * p2.y - 2 * m0y - m1y;
        const bz = -3 * p1.z + 3 * p2.z - 2 * m0z - m1z;

        return {
            x: ax * t3 + bx * t2 + m0x * t + p1.x,
            y: ay * t3 + by * t2 + m0y * t + p1.y,
            z: az * t3 + bz * t2 + m0z * t + p1.z
        };
    }

    addWaypointAtCamera() {
        const pos = this.camera ? Array.from(this.camera.position) : [0, 2, 5];
        const target = this.camera ? Array.from(this.camera.target) : [0, 0, 0];
        const fov = this.camera ? this.camera.fov * 180 / Math.PI : 60;

        const newTimestamp = this.currentTime;

        const wp = {
            position: { x: pos[0], y: pos[1], z: pos[2] },
            target: { x: target[0], y: target[1], z: target[2] },
            up: { x: 0, y: 1, z: 0 },
            timestamp: newTimestamp,
            fov: fov
        };

        this.waypoints.push(wp);
        this.waypoints.sort((a, b) => a.timestamp - b.timestamp);

        this.selectedWaypointIndex = this.waypoints.indexOf(wp);
        this.updateWaypointList();
        this.updateWaypointInputs();
        this.drawTimeline();

        if (this.onWaypointsChanged) this.onWaypointsChanged(this.waypoints);
    }

    removeSelectedWaypoint() {
        if (this.selectedWaypointIndex < 0 || this.selectedWaypointIndex >= this.waypoints.length) return;
        if (this.waypoints.length <= 2) return;

        this.waypoints.splice(this.selectedWaypointIndex, 1);
        this.selectedWaypointIndex = Math.min(this.selectedWaypointIndex, this.waypoints.length - 1);
        this.updateWaypointList();
        this.updateWaypointInputs();
        this.drawTimeline();

        if (this.onWaypointsChanged) this.onWaypointsChanged(this.waypoints);
    }

    updateWaypointFromInputs() {
        if (this.selectedWaypointIndex < 0 || this.selectedWaypointIndex >= this.waypoints.length) return;

        const wp = this.waypoints[this.selectedWaypointIndex];
        if (this.waypointPosX) wp.position.x = parseFloat(this.waypointPosX.value) || 0;
        if (this.waypointPosY) wp.position.y = parseFloat(this.waypointPosY.value) || 0;
        if (this.waypointPosZ) wp.position.z = parseFloat(this.waypointPosZ.value) || 0;
        if (this.waypointTargetX) wp.target.x = parseFloat(this.waypointTargetX.value) || 0;
        if (this.waypointTargetY) wp.target.y = parseFloat(this.waypointTargetY.value) || 0;
        if (this.waypointTargetZ) wp.target.z = parseFloat(this.waypointTargetZ.value) || 0;
        if (this.waypointTimestamp) wp.timestamp = parseFloat(this.waypointTimestamp.value) || 0;
        if (this.waypointFov) wp.fov = parseFloat(this.waypointFov.value) || 60;

        this.waypoints.sort((a, b) => a.timestamp - b.timestamp);
        this.updateWaypointList();
        this.drawTimeline();

        if (this.onWaypointsChanged) this.onWaypointsChanged(this.waypoints);
    }

    updateWaypointInputs() {
        if (this.selectedWaypointIndex < 0 || this.selectedWaypointIndex >= this.waypoints.length) return;

        const wp = this.waypoints[this.selectedWaypointIndex];
        if (this.waypointPosX) this.waypointPosX.value = wp.position.x.toFixed(2);
        if (this.waypointPosY) this.waypointPosY.value = wp.position.y.toFixed(2);
        if (this.waypointPosZ) this.waypointPosZ.value = wp.position.z.toFixed(2);
        if (this.waypointTargetX) this.waypointTargetX.value = wp.target.x.toFixed(2);
        if (this.waypointTargetY) this.waypointTargetY.value = wp.target.y.toFixed(2);
        if (this.waypointTargetZ) this.waypointTargetZ.value = wp.target.z.toFixed(2);
        if (this.waypointTimestamp) this.waypointTimestamp.value = wp.timestamp.toFixed(2);
        if (this.waypointFov) this.waypointFov.value = wp.fov.toFixed(1);
    }

    updateWaypointList() {
        if (!this.waypointList) return;
        this.waypointList.innerHTML = '';

        this.waypoints.forEach((wp, i) => {
            const item = document.createElement('div');
            item.className = 'waypoint-item' + (i === this.selectedWaypointIndex ? ' selected' : '');
            item.textContent = `WP${i}: t=${wp.timestamp.toFixed(1)}s pos=(${wp.position.x.toFixed(1)},${wp.position.y.toFixed(1)},${wp.position.z.toFixed(1)})`;
            item.addEventListener('click', () => {
                this.selectedWaypointIndex = i;
                this.updateWaypointList();
                this.updateWaypointInputs();
                this.previewAtTime(wp.timestamp);
                this.currentTime = wp.timestamp;
                if (this.timeSlider) this.timeSlider.value = this.currentTime;
                if (this.timeDisplay) this.timeDisplay.textContent = this.currentTime.toFixed(2) + 's';
                this.drawTimeline();
            });
            this.waypointList.appendChild(item);
        });
    }

    drawTimeline() {
        if (!this.timelineCtx) return;
        const ctx = this.timelineCtx;
        const w = this.timelineCanvas.width;
        const h = this.timelineCanvas.height;

        ctx.clearRect(0, 0, w, h);

        ctx.fillStyle = '#1a1a2e';
        ctx.fillRect(0, 0, w, h);

        ctx.strokeStyle = '#333355';
        ctx.lineWidth = 1;
        const gridStep = this.duration > 30 ? 10 : this.duration > 10 ? 5 : 1;
        for (let t = 0; t <= this.duration; t += gridStep) {
            const x = (t / this.duration) * w;
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, h);
            ctx.stroke();

            ctx.fillStyle = '#666688';
            ctx.font = '10px monospace';
            ctx.fillText(t.toFixed(0) + 's', x + 2, h - 4);
        }

        if (this.waypoints.length >= 2) {
            ctx.strokeStyle = '#4488ff';
            ctx.lineWidth = 2;
            ctx.beginPath();

            const steps = 200;
            for (let i = 0; i <= steps; i++) {
                const t = (i / steps) * this.duration;
                const cam = this.interpolateCamera(t);
                const x = (t / this.duration) * w;
                const y = h * 0.5 - (cam.position.y / 10) * h * 0.3;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
        }

        this.waypoints.forEach((wp, i) => {
            const x = (wp.timestamp / this.duration) * w;

            ctx.fillStyle = i === this.selectedWaypointIndex ? '#ffaa00' : '#44aaff';
            ctx.beginPath();
            ctx.arc(x, h * 0.5, i === this.selectedWaypointIndex ? 7 : 5, 0, Math.PI * 2);
            ctx.fill();

            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.arc(x, h * 0.5, i === this.selectedWaypointIndex ? 7 : 5, 0, Math.PI * 2);
            ctx.stroke();
        });

        if (this.currentTime >= 0 && this.currentTime <= this.duration) {
            const x = (this.currentTime / this.duration) * w;
            ctx.strokeStyle = '#ff4444';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, h);
            ctx.stroke();

            ctx.fillStyle = '#ff4444';
            ctx.beginPath();
            ctx.moveTo(x - 5, 0);
            ctx.lineTo(x + 5, 0);
            ctx.lineTo(x, 8);
            ctx.closePath();
            ctx.fill();
        }
    }

    onTimelineMouseDown(e) {
        const rect = this.timelineCanvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const xRatio = mx / this.timelineCanvas.width;
        const t = xRatio * this.duration;

        let closestIdx = -1;
        let closestDist = 15;

        this.waypoints.forEach((wp, i) => {
            const wpX = (wp.timestamp / this.duration) * this.timelineCanvas.width;
            const dist = Math.abs(wpX - mx);
            if (dist < closestDist) {
                closestDist = dist;
                closestIdx = i;
            }
        });

        if (closestIdx >= 0) {
            this.selectedWaypointIndex = closestIdx;
            this.isDraggingWaypoint = true;
            this.updateWaypointList();
            this.updateWaypointInputs();
        } else {
            this.dragTimeline = true;
            this.currentTime = t;
            if (this.timeSlider) this.timeSlider.value = t;
            if (this.timeDisplay) this.timeDisplay.textContent = t.toFixed(2) + 's';
            this.previewAtTime(t);
        }

        this.drawTimeline();
    }

    onTimelineMouseMove(e) {
        const rect = this.timelineCanvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const t = Math.max(0, Math.min(this.duration, (mx / this.timelineCanvas.width) * this.duration));

        if (this.isDraggingWaypoint && this.selectedWaypointIndex >= 0) {
            this.waypoints[this.selectedWaypointIndex].timestamp = t;
            this.waypoints.sort((a, b) => a.timestamp - b.timestamp);
            this.updateWaypointList();
            this.updateWaypointInputs();
            this.drawTimeline();
        } else if (this.dragTimeline) {
            this.currentTime = t;
            if (this.timeSlider) this.timeSlider.value = t;
            if (this.timeDisplay) this.timeDisplay.textContent = t.toFixed(2) + 's';
            this.previewAtTime(t);
            this.drawTimeline();
        }
    }

    onTimelineMouseUp() {
        this.isDraggingWaypoint = false;
        this.dragTimeline = false;
    }

    requestExport() {
        if (this.waypoints.length < 2) {
            alert('至少需要 2 个航点才能导出视频');
            return;
        }

        if (this.exportWidthInput) this.exportWidth = parseInt(this.exportWidthInput.value) || 1920;
        if (this.exportHeightInput) this.exportHeight = parseInt(this.exportHeightInput.value) || 1080;
        if (this.exportFPSInput) this.exportFPS = parseInt(this.exportFPSInput.value) || 30;
        if (this.exportCodecSelect) this.exportCodec = this.exportCodecSelect.value;
        if (this.exportCRFSlider) this.exportCRF = parseInt(this.exportCRFSlider.value);
        if (this.exportBitrateInput) this.exportBitrate = parseInt(this.exportBitrateInput.value) || 0;

        const exportParams = {
            width: this.exportWidth,
            height: this.exportHeight,
            fps: this.exportFPS,
            codec: this.exportCodec,
            crf: this.exportCRF,
            bitrate: this.exportBitrate,
            loop: this.loop,
            uniformSpeed: this.uniformSpeed,
            waypoints: this.waypoints.map(wp => ({
                position: [wp.position.x, wp.position.y, wp.position.z],
                target: [wp.target.x, wp.target.y, wp.target.z],
                up: [wp.up.x, wp.up.y, wp.up.z],
                timestamp: wp.timestamp,
                fov: wp.fov
            }))
        };

        if (this.onExportRequested) this.onExportRequested(exportParams);
    }

    loadWaypointsFromJSON(data) {
        this.waypoints = data.waypoints.map(wp => ({
            position: { x: wp.position[0], y: wp.position[1], z: wp.position[2] },
            target: { x: wp.target[0], y: wp.target[1], z: wp.target[2] },
            up: { x: wp.up[0], y: wp.up[1], z: wp.up[2] },
            timestamp: wp.timestamp,
            fov: wp.fov
        }));

        if (data.loop !== undefined) {
            this.loop = data.loop;
            if (this.loopToggle) {
                if (this.loop) this.loopToggle.classList.add('active');
                else this.loopToggle.classList.remove('active');
            }
        }

        if (this.waypoints.length > 0) {
            this.duration = this.waypoints[this.waypoints.length - 1].timestamp;
            if (this.durationInput) this.durationInput.value = this.duration;
            if (this.timeSlider) this.timeSlider.max = this.duration;
        }

        this.selectedWaypointIndex = 0;
        this.updateWaypointList();
        this.updateWaypointInputs();
        this.drawTimeline();
    }

    exportWaypointsToJSON() {
        return {
            loop: this.loop,
            waypoints: this.waypoints.map(wp => ({
                position: [wp.position.x, wp.position.y, wp.position.z],
                target: [wp.target.x, wp.target.y, wp.target.z],
                up: [wp.up.x, wp.up.y, wp.up.z],
                timestamp: wp.timestamp,
                fov: wp.fov
            }))
        };
    }
}
