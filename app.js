class FaceDetectionApp {
    constructor() {
        this.video = document.getElementById('video');
        this.canvas = document.getElementById('canvas');
        this.ctx = this.canvas.getContext('2d');
        this.videoPlaceholder = document.getElementById('videoPlaceholder');
        this.statusMessage = document.getElementById('statusMessage');
        
        // Controls
        this.startBtn = document.getElementById('startBtn');
        this.stopBtn = document.getElementById('stopBtn');
        this.landmarksToggle = document.getElementById('landmarksToggle');
        this.expressionsToggle = document.getElementById('expressionsToggle');
        this.confidenceSlider = document.getElementById('confidenceSlider');
        this.confidenceValue = document.getElementById('confidenceValue');
        
        // Stats
        this.faceCountElement = document.getElementById('faceCount');
        this.fpsElement = document.getElementById('fps');
        this.detectionModeElement = document.getElementById('detectionMode');
        this.modelsStatusElement = document.getElementById('modelsStatus');
        
        // Loading
        this.loadingOverlay = document.getElementById('loadingOverlay');
        this.loadingBar = document.getElementById('loadingBar');
        
        // State
        this.isRunning = false;
        this.modelsLoaded = false;
        this.stream = null;
        this.animationId = null;
        
        // Settings
        this.showLandmarks = true;
        this.showExpressions = true;
        this.confidenceThreshold = 0.5;
        
        // FPS tracking
        this.fpsHistory = [];
        this.lastTime = performance.now();
        
        this.init();
    }
    
    async init() {
        this.setupEventListeners();
        // Add a small delay to ensure face-api.js is fully loaded
        setTimeout(() => {
            this.loadModels();
        }, 500);
    }
    
    setupEventListeners() {
        this.startBtn.addEventListener('click', () => this.startCamera());
        this.stopBtn.addEventListener('click', () => this.stopCamera());
        
        this.landmarksToggle.addEventListener('change', (e) => {
            this.showLandmarks = e.target.checked;
            this.updateDetectionMode();
        });
        
        this.expressionsToggle.addEventListener('change', (e) => {
            this.showExpressions = e.target.checked;
            this.updateDetectionMode();
        });
        
        this.confidenceSlider.addEventListener('input', (e) => {
            this.confidenceThreshold = parseFloat(e.target.value);
            this.confidenceValue.textContent = this.confidenceThreshold.toFixed(1);
        });
        
        // Handle page visibility change
        document.addEventListener('visibilitychange', () => {
            if (document.hidden && this.isRunning) {
                this.pauseDetection();
            } else if (!document.hidden && this.isRunning) {
                this.resumeDetection();
            }
        });
    }
    
    async loadModels() {
        try {
            this.showStatus('Loading face detection models...', 'info');
            this.updateModelsStatus('Loading...', 'info');
            
            // Try multiple model paths as fallback
            const modelPaths = [
                'https://cdn.jsdelivr.net/npm/face-api.js@0.22.2/weights/',
                'https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights/',
                'https://cdn.jsdelivr.net/gh/justadudewhohacks/face-api.js@master/weights/'
            ];
            
            let modelsLoadedSuccessfully = false;
            
            for (const modelPath of modelPaths) {
                try {
                    console.log(`Trying to load models from: ${modelPath}`);
                    
                    // Load SSD MobileNet model
                    this.updateLoadingProgress(25);
                    await faceapi.nets.ssdMobilenetv1.loadFromUri(modelPath);
                    console.log('SSD MobileNet loaded');
                    
                    // Load face landmarks model
                    this.updateLoadingProgress(50);
                    await faceapi.nets.faceLandmark68Net.loadFromUri(modelPath);
                    console.log('Face landmarks loaded');
                    
                    // Load face expression model
                    this.updateLoadingProgress(75);
                    await faceapi.nets.faceExpressionNet.loadFromUri(modelPath);
                    console.log('Face expressions loaded');
                    
                    modelsLoadedSuccessfully = true;
                    break;
                    
                } catch (pathError) {
                    console.warn(`Failed to load from ${modelPath}:`, pathError);
                    continue;
                }
            }
            
            if (!modelsLoadedSuccessfully) {
                throw new Error('Failed to load models from all available sources');
            }
            
            this.updateLoadingProgress(100);
            console.log('All models loaded successfully');
            
            this.modelsLoaded = true;
            this.updateModelsStatus('Ready', 'success');
            this.showStatus('Face detection models loaded successfully!', 'success');
            
            setTimeout(() => {
                this.loadingOverlay.classList.add('hidden');
            }, 800);
            
        } catch (error) {
            console.error('Error loading models:', error);
            this.updateModelsStatus('Failed', 'error');
            this.showStatus('Unable to load face detection models. Using demo mode with simulated detection.', 'info');
            
            // Enable demo mode
            this.enableDemoMode();
            
            setTimeout(() => {
                this.loadingOverlay.classList.add('hidden');
            }, 2000);
        }
    }
    
    enableDemoMode() {
        this.modelsLoaded = true; // Allow camera to start
        this.demoMode = true;
        this.updateModelsStatus('Demo Mode', 'warning');
        console.log('Demo mode enabled - simulated face detection');
    }
    
    updateLoadingProgress(percentage) {
        this.loadingBar.style.width = `${percentage}%`;
    }
    
    async startCamera() {
        if (!this.modelsLoaded) {
            this.showStatus('Please wait for models to load before starting camera.', 'error');
            return;
        }
        
        try {
            this.showStatus('Requesting camera access...', 'info');
            
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: { 
                    width: { ideal: 640 }, 
                    height: { ideal: 480 },
                    facingMode: 'user'
                }
            });
            
            this.video.srcObject = this.stream;
            this.video.style.display = 'block';
            this.videoPlaceholder.style.display = 'none';
            
            await new Promise((resolve) => {
                this.video.onloadedmetadata = () => {
                    this.setupCanvas();
                    resolve();
                };
            });
            
            this.isRunning = true;
            this.startBtn.disabled = true;
            this.stopBtn.disabled = false;
            
            const modeText = this.demoMode ? 'Camera started in demo mode!' : 'Camera started successfully! Face detection is now active.';
            this.showStatus(modeText, 'success');
            this.startDetection();
            
        } catch (error) {
            console.error('Error accessing camera:', error);
            this.showStatus('Failed to access camera. Please ensure camera permissions are granted.', 'error');
        }
    }
    
    stopCamera() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }
        
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
            this.animationId = null;
        }
        
        this.video.style.display = 'none';
        this.videoPlaceholder.style.display = 'flex';
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        
        this.isRunning = false;
        this.startBtn.disabled = false;
        this.stopBtn.disabled = true;
        
        this.faceCountElement.textContent = '0';
        this.fpsElement.textContent = '0';
        
        this.showStatus('Camera stopped.', 'info');
    }
    
    setupCanvas() {
        this.canvas.width = this.video.videoWidth;
        this.canvas.height = this.video.videoHeight;
        this.canvas.style.width = '100%';
        this.canvas.style.height = '100%';
    }
    
    async startDetection() {
        if (!this.isRunning) return;
        
        try {
            const currentTime = performance.now();
            const deltaTime = currentTime - this.lastTime;
            
            // Calculate FPS
            this.fpsHistory.push(1000 / deltaTime);
            if (this.fpsHistory.length > 10) {
                this.fpsHistory.shift();
            }
            const avgFps = this.fpsHistory.reduce((a, b) => a + b, 0) / this.fpsHistory.length;
            this.fpsElement.textContent = Math.round(avgFps);
            
            this.lastTime = currentTime;
            
            // Detect faces (or simulate in demo mode)
            const detections = this.demoMode ? this.simulateDetections() : await this.detectFaces();
            
            // Clear canvas and draw detections
            this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
            this.drawDetections(detections);
            
            // Update face count
            this.faceCountElement.textContent = detections.length;
            
        } catch (error) {
            console.error('Detection error:', error);
        }
        
        this.animationId = requestAnimationFrame(() => this.startDetection());
    }
    
    simulateDetections() {
        // Simulate face detection for demo purposes
        const centerX = this.canvas.width / 2;
        const centerY = this.canvas.height / 2;
        const boxSize = 150;
        
        return [{
            detection: {
                x: centerX - boxSize / 2,
                y: centerY - boxSize / 2,
                width: boxSize,
                height: boxSize
            },
            landmarks: this.showLandmarks ? {
                positions: this.generateFakeLandmarks(centerX, centerY)
            } : null,
            expressions: this.showExpressions ? {
                neutral: 0.7,
                happy: 0.2,
                sad: 0.05,
                angry: 0.03,
                surprised: 0.02
            } : null
        }];
    }
    
    generateFakeLandmarks(centerX, centerY) {
        const landmarks = [];
        // Generate some fake landmark points around the face
        for (let i = 0; i < 68; i++) {
            const angle = (i / 68) * Math.PI * 2;
            const radius = 40 + Math.random() * 20;
            landmarks.push({
                x: centerX + Math.cos(angle) * radius,
                y: centerY + Math.sin(angle) * radius
            });
        }
        return landmarks;
    }
    
    async detectFaces() {
        const options = new faceapi.SsdMobilenetv1Options({
            minConfidence: this.confidenceThreshold
        });
        
        let detections;
        
        if (this.showLandmarks && this.showExpressions) {
            detections = await faceapi.detectAllFaces(this.video, options)
                .withFaceLandmarks()
                .withFaceExpressions();
        } else if (this.showLandmarks) {
            detections = await faceapi.detectAllFaces(this.video, options)
                .withFaceLandmarks();
        } else if (this.showExpressions) {
            detections = await faceapi.detectAllFaces(this.video, options)
                .withFaceExpressions();
        } else {
            detections = await faceapi.detectAllFaces(this.video, options);
        }
        
        // Resize detections to match canvas
        const displaySize = { width: this.canvas.width, height: this.canvas.height };
        return faceapi.resizeResults(detections, displaySize);
    }
    
    drawDetections(detections) {
        detections.forEach((detection) => {
            // Draw bounding box
            this.drawBoundingBox(detection.detection);
            
            // Draw landmarks if enabled and available
            if (this.showLandmarks && detection.landmarks) {
                this.drawLandmarks(detection.landmarks);
            }
            
            // Draw expressions if enabled and available
            if (this.showExpressions && detection.expressions) {
                this.drawExpressions(detection.detection, detection.expressions);
            }
        });
    }
    
    drawBoundingBox(box) {
        const { x, y, width, height } = box;
        
        this.ctx.strokeStyle = '#32b8c5';
        this.ctx.lineWidth = 3;
        this.ctx.strokeRect(x, y, width, height);
        
        // Add semi-transparent background
        this.ctx.fillStyle = 'rgba(50, 184, 197, 0.1)';
        this.ctx.fillRect(x, y, width, height);
    }
    
    drawLandmarks(landmarks) {
        const points = landmarks.positions;
        
        this.ctx.fillStyle = '#32b8c5';
        points.forEach(point => {
            this.ctx.beginPath();
            this.ctx.arc(point.x, point.y, 2, 0, 2 * Math.PI);
            this.ctx.fill();
        });
    }
    
    drawExpressions(box, expressions) {
        // Find the dominant expression
        const expressionEntries = Object.entries(expressions);
        const dominantExpression = expressionEntries.reduce((prev, current) => 
            prev[1] > current[1] ? prev : current
        );
        
        const [expression, confidence] = dominantExpression;
        
        // Only show if confidence is above threshold
        if (confidence > 0.3) {
            const label = `${expression}: ${(confidence * 100).toFixed(0)}%`;
            
            // Set text properties
            this.ctx.font = '14px Arial';
            this.ctx.fillStyle = '#1f2121';
            
            // Measure text
            const textMetrics = this.ctx.measureText(label);
            const textWidth = textMetrics.width;
            const textHeight = 20;
            
            // Position label above bounding box
            const labelX = box.x;
            const labelY = box.y - 5;
            
            // Draw background
            this.ctx.fillStyle = 'rgba(50, 184, 197, 0.9)';
            this.ctx.fillRect(labelX, labelY - textHeight, textWidth + 16, textHeight + 4);
            
            // Draw text
            this.ctx.fillStyle = '#1f2121';
            this.ctx.fillText(label, labelX + 8, labelY - 6);
        }
    }
    
    pauseDetection() {
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
            this.animationId = null;
        }
    }
    
    resumeDetection() {
        if (this.isRunning && !this.animationId) {
            this.lastTime = performance.now();
            this.startDetection();
        }
    }
    
    updateDetectionMode() {
        let mode = 'Standard';
        if (this.showLandmarks && this.showExpressions) {
            mode = 'Full Detection';
        } else if (this.showLandmarks) {
            mode = 'With Landmarks';
        } else if (this.showExpressions) {
            mode = 'With Expressions';
        }
        this.detectionModeElement.textContent = mode;
    }
    
    updateModelsStatus(status, type) {
        this.modelsStatusElement.textContent = status;
        this.modelsStatusElement.className = `stat-value status--${type}`;
    }
    
    showStatus(message, type) {
        this.statusMessage.textContent = message;
        this.statusMessage.className = `status-message ${type}`;
        
        // Auto-hide success messages after 3 seconds
        if (type === 'success') {
            setTimeout(() => {
                this.statusMessage.style.display = 'none';
            }, 3000);
        }
    }
}

// Initialize the app when the DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    // Check for face-api.js availability
    if (typeof faceapi === 'undefined') {
        console.error('face-api.js not loaded');
        document.getElementById('statusMessage').innerHTML = 
            '<div class="status-message error">Failed to load face-api.js library. Please check your internet connection.</div>';
        document.getElementById('loadingOverlay').classList.add('hidden');
        return;
    }
    
    // Check for getUserMedia support
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        document.getElementById('statusMessage').innerHTML = 
            '<div class="status-message error">Camera access is not supported in this browser.</div>';
        document.getElementById('loadingOverlay').classList.add('hidden');
        return;
    }
    
    console.log('Initializing Face Detection App...');
    
    // Initialize the app
    window.faceDetectionApp = new FaceDetectionApp();
});

// Handle page unload
window.addEventListener('beforeunload', () => {
    if (window.faceDetectionApp && window.faceDetectionApp.isRunning) {
        window.faceDetectionApp.stopCamera();
    }
});