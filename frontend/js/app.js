/**
 * Surveillance Analytics Dashboard - Frontend Application
 * Handles UI interactions, API calls, and real-time updates
 */

// Configuration
const CONFIG = {
    apiUrl: 'http://localhost:5000',
    refreshInterval: 30000, // 30 seconds
    maxEventsPerPage: 20
};

// State Management
const state = {
    currentPage: 'dashboard',
    events: [],
    stats: {},
    pagination: {
        page: 1,
        totalPages: 1
    },
    selectedEvent: null,
    thresholds: {
        fighting: 75,
        smoking: 70,
        phone_usage: 65,
        loitering: 60,
        unsafe_posture: 70
    }
};

// DOM Elements
const elements = {
    // Navigation
    navItems: document.querySelectorAll('.nav-item'),
    pages: document.querySelectorAll('.page'),
    pageTitle: document.getElementById('page-title'),
    
    // Dashboard
    statVideos: document.getElementById('stat-videos'),
    statEvents: document.getElementById('stat-events'),
    statPending: document.getElementById('stat-pending'),
    statConfidence: document.getElementById('stat-confidence'),
    eventCount: document.getElementById('event-count'),
    recentEvents: document.getElementById('recent-events'),
    
    // Upload
    uploadZone: document.getElementById('upload-zone'),
    fileInput: document.getElementById('file-input'),
    uploadProgress: document.getElementById('upload-progress'),
    uploadFilename: document.getElementById('upload-filename'),
    uploadPercent: document.getElementById('upload-percent'),
    progressFill: document.getElementById('progress-fill'),
    uploadStatus: document.getElementById('upload-status'),
    startAnalysis: document.getElementById('start-analysis'),
    
    // Events
    eventsTableBody: document.getElementById('events-table-body'),
    typeFilter: document.getElementById('type-filter'),
    statusFilter: document.getElementById('status-filter'),
    prevPage: document.getElementById('prev-page'),
    nextPage: document.getElementById('next-page'),
    currentPageEl: document.getElementById('current-page'),
    totalPagesEl: document.getElementById('total-pages'),
    
    // Modal
    eventModal: document.getElementById('event-modal'),
    modalClose: document.getElementById('modal-close'),
    evidenceVideo: document.getElementById('evidence-video'),
    modalType: document.getElementById('modal-type'),
    modalConfidence: document.getElementById('modal-confidence'),
    modalTimestamp: document.getElementById('modal-timestamp'),
    modalExplanation: document.getElementById('modal-explanation'),
    modalFaces: document.getElementById('modal-faces'),
    markReviewed: document.getElementById('mark-reviewed'),
    downloadEvidence: document.getElementById('download-evidence'),
    
    // Settings
    thresholdSliders: document.querySelectorAll('.threshold-slider'),
    saveSettings: document.getElementById('save-settings'),
    apiUrl: document.getElementById('api-url'),
    
    // Notifications
    notificationBtn: document.getElementById('notification-btn'),
    toastContainer: document.getElementById('toast-container')
};

// ============================================
// Navigation
// ============================================
function initNavigation() {
    elements.navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const page = item.dataset.page;
            navigateTo(page);
        });
    });
}

function navigateTo(page) {
    // Update active nav item
    elements.navItems.forEach(item => {
        item.classList.toggle('active', item.dataset.page === page);
    });
    
    // Show active page
    elements.pages.forEach(p => {
        p.classList.toggle('active', p.id === `${page}-page`);
    });
    
    // Update title
    const titles = {
        dashboard: 'Dashboard',
        upload: 'Upload Video',
        events: 'Events',
        analytics: 'Analytics',
        settings: 'Settings'
    };
    elements.pageTitle.textContent = titles[page] || 'Dashboard';
    
    state.currentPage = page;
    
    // Load page-specific data
    if (page === 'dashboard') {
        loadDashboardData();
    } else if (page === 'events') {
        loadEvents();
    }
}

// ============================================
// API Functions
// ============================================
async function apiRequest(endpoint, options = {}) {
    try {
        const response = await fetch(`${CONFIG.apiUrl}${endpoint}`, {
            headers: {
                'Content-Type': 'application/json',
                ...options.headers
            },
            ...options
        });

        if (!response.ok) {
            // Try to parse structured error from server
            let body = null;
            try { body = await response.json(); } catch (e) { /* ignore */ }
            const msg = (body && (body.error || body.message)) || `API Error: ${response.status}`;
            const err = new Error(msg);
            err.status = response.status;
            err.body = body;
            showToast(msg, 'error');
            throw err;
        }

        return await response.json();
    } catch (error) {
        console.error('API Request failed:', error);
        // If the error already produced a toast above, avoid duplicate toasts
        if (!error._toasted) showToast('API request failed. Is the server running?', 'error');
        throw error;
    }
}

async function loadStats() {
    try {
        const stats = await apiRequest('/api/stats');
        state.stats = stats;
        updateStatsUI(stats);
    } catch (error) {
        // Use mock data if API is unavailable
        updateStatsUI({
            total_videos: 12,
            total_events: 47,
            unreviewed_events: 8,
            avg_confidence_by_type: { overall: 0.78 }
        });
    }
}

async function loadEvents(page = 1) {
    try {
        const type = elements.typeFilter?.value || '';
        const params = new URLSearchParams({
            page: page,
            per_page: CONFIG.maxEventsPerPage
        });
        if (type) params.append('type', type);
        
        const data = await apiRequest(`/api/events?${params}`);
        state.events = data.events;
        state.pagination = data.pagination;
        updateEventsUI();
    } catch (error) {
        // Use mock data
        updateEventsUI();
    }
}

async function uploadVideo(file) {
    const formData = new FormData();
    formData.append('video', file);

    try {
        elements.uploadProgress.classList.remove('hidden');
        elements.uploadFilename.textContent = file.name;
        elements.startAnalysis.disabled = true;

        // Simulate progress (actual upload would use XMLHttpRequest for progress)
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += Math.random() * 15;
            if (progress > 90) progress = 90;
            updateUploadProgress(progress);
        }, 200);

        const response = await fetch(`${CONFIG.apiUrl}/api/upload`, {
            method: 'POST',
            body: formData
        });

        clearInterval(progressInterval);
        updateUploadProgress(100);

        const data = await response.json();
        if (!response.ok) {
            // Server returned structured error
            elements.uploadStatus.textContent = `Upload failed: ${data?.error || 'Unknown error'}`;
            showToast(`Upload failed: ${data?.error || 'Unknown error'}`, 'error');
            elements.startAnalysis.disabled = true;
            return data;
        }

        // If server indicates the uploaded video is not processable, show message
        if (data && data.processable === false) {
            elements.uploadStatus.textContent = `Upload complete but file not processable: ${data.error || 'Unsupported video'}`;
            showToast(`File not processable: ${data.error || 'Unsupported video'}`, 'error');
            elements.startAnalysis.disabled = true;
            return data;
        }

        // Successful and processable
        elements.uploadStatus.textContent = 'Upload complete! Ready to analyze.';
        showToast('Video uploaded successfully!', 'success');
        elements.startAnalysis.disabled = false;

        return data;
    } catch (error) {
        elements.uploadStatus.textContent = 'Upload failed. Please try again.';
        showToast('Upload failed', 'error');
        elements.startAnalysis.disabled = true;
        throw error;
    }
}

async function analyzeVideo(videoId) {
    // Prevent multiple concurrent analysis runs
    if (elements.startAnalysis.disabled) return;
    elements.startAnalysis.disabled = true;

    try {
        elements.uploadStatus.textContent = 'Analyzing video...';

        const data = await apiRequest(`/api/analyze/${videoId}`, {
            method: 'POST'
        });

        elements.uploadStatus.textContent = `Analysis complete! ${data.anomalies_detected} anomalies detected.`;
        showToast(`Found ${data.anomalies_detected} anomalies`, 'success');

        // Refresh dashboard
        loadDashboardData();

        elements.startAnalysis.disabled = false;
        return data;
    } catch (error) {
        if (error && error.status === 503) {
            elements.uploadStatus.textContent = 'Server cannot process videos at this time. Please try later.';
            showToast(error.message || 'Server unavailable', 'error');
            elements.startAnalysis.disabled = true;
        } else {
            elements.uploadStatus.textContent = 'Analysis failed. Please try again.';
            showToast(error.message || 'Analysis failed', 'error');
            elements.startAnalysis.disabled = false;
        }
        throw error;
    }
}

// ============================================
// UI Update Functions
// ============================================
function updateStatsUI(stats) {
    if (elements.statVideos) {
        elements.statVideos.textContent = stats.total_videos || 0;
    }
    if (elements.statEvents) {
        elements.statEvents.textContent = stats.total_events || 0;
    }
    if (elements.statPending) {
        elements.statPending.textContent = stats.unreviewed_events || 0;
    }
    if (elements.eventCount) {
        elements.eventCount.textContent = stats.unreviewed_events || 0;
    }
    
    // Calculate average confidence
    const avgConf = stats.avg_confidence_by_type?.overall || 0.78;
    if (elements.statConfidence) {
        elements.statConfidence.textContent = `${Math.round(avgConf * 100)}%`;
    }
}

function updateEventsUI() {
    if (!elements.eventsTableBody) return;
    
    // Mock events if none loaded
    const events = state.events.length ? state.events : getMockEvents();
    
    elements.eventsTableBody.innerHTML = events.map(event => `
        <tr data-id="${event.id || event.event_id}">
            <td>
                <span class="type-badge ${event.type}">${formatType(event.type)}</span>
            </td>
            <td>${formatTimestamp(event.created_at || event.timestamp)}</td>
            <td>
                <span class="confidence-badge ${getConfidenceLevel(event.confidence)}">
                    ${Math.round(event.confidence * 100)}%
                </span>
            </td>
            <td>${event.video_name || 'camera_01.mp4'}</td>
            <td>
                <span class="status-badge ${event.reviewed ? 'reviewed' : 'unreviewed'}">
                    ${event.reviewed ? 'Reviewed' : 'Unreviewed'}
                </span>
            </td>
            <td>
                <button class="action-btn view" title="View Details" onclick="openEventModal('${event.id || event.event_id}')">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>
                        <circle cx="12" cy="12" r="3"/>
                    </svg>
                </button>
                <button class="action-btn download" title="Download Evidence">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                        <polyline points="7 10 12 15 17 10"/>
                        <line x1="12" y1="15" x2="12" y2="3"/>
                    </svg>
                </button>
            </td>
        </tr>
    `).join('');
    
    // Update pagination
    if (elements.currentPageEl) {
        elements.currentPageEl.textContent = state.pagination.page;
    }
    if (elements.totalPagesEl) {
        elements.totalPagesEl.textContent = state.pagination.totalPages || 1;
    }
    if (elements.prevPage) {
        elements.prevPage.disabled = state.pagination.page <= 1;
    }
    if (elements.nextPage) {
        elements.nextPage.disabled = state.pagination.page >= state.pagination.totalPages;
    }
}

function updateRecentEvents() {
    if (!elements.recentEvents) return;
    
    const events = state.events.length ? state.events.slice(0, 3) : getMockEvents().slice(0, 3);
    
    elements.recentEvents.innerHTML = events.map(event => `
        <div class="event-item" onclick="openEventModal('${event.id || event.event_id}')">
            <div class="event-icon ${event.type}">
                ${getEventIcon(event.type)}
            </div>
            <div class="event-details">
                <span class="event-type">${formatType(event.type)}</span>
                <span class="event-time">${getRelativeTime(event.created_at || new Date())}</span>
            </div>
            <span class="event-confidence ${getConfidenceLevel(event.confidence)}">
                ${Math.round(event.confidence * 100)}%
            </span>
        </div>
    `).join('');
}

function updateUploadProgress(percent) {
    if (elements.progressFill) {
        elements.progressFill.style.width = `${percent}%`;
    }
    if (elements.uploadPercent) {
        elements.uploadPercent.textContent = `${Math.round(percent)}%`;
    }
}

// ============================================
// Modal Functions
// ============================================
function openEventModal(eventId) {
    const event = state.events.find(e => (e.id || e.event_id) === eventId) || getMockEvents()[0];
    state.selectedEvent = event;
    
    if (elements.modalType) {
        elements.modalType.textContent = formatType(event.type);
    }
    if (elements.modalConfidence) {
        elements.modalConfidence.textContent = `${Math.round(event.confidence * 100)}%`;
    }
    if (elements.modalTimestamp) {
        elements.modalTimestamp.textContent = formatTimestamp(event.timestamp);
    }
    if (elements.modalExplanation) {
        elements.modalExplanation.textContent = event.explanation || 
            'Anomaly detected with high confidence. Multiple visual and behavioral indicators present.';
    }
    
    if (elements.eventModal) {
        elements.eventModal.classList.add('active');
    }
}

function closeEventModal() {
    if (elements.eventModal) {
        elements.eventModal.classList.remove('active');
    }
    state.selectedEvent = null;
}

// ============================================
// Upload Handling
// ============================================
function initUpload() {
    if (!elements.uploadZone) return;
    
    // Click to upload
    elements.uploadZone.addEventListener('click', () => {
        elements.fileInput?.click();
    });
    
    // File input change
    elements.fileInput?.addEventListener('change', (e) => {
        const file = e.target.files?.[0];
        if (file) handleFileUpload(file);
    });
    
    // Drag and drop
    elements.uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        elements.uploadZone.classList.add('dragover');
    });
    
    elements.uploadZone.addEventListener('dragleave', () => {
        elements.uploadZone.classList.remove('dragover');
    });
    
    elements.uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        elements.uploadZone.classList.remove('dragover');
        const file = e.dataTransfer.files?.[0];
        if (file) handleFileUpload(file);
    });
    
    // Start analysis button
    elements.startAnalysis?.addEventListener('click', () => {
        if (state.uploadedVideoId) {
            analyzeVideo(state.uploadedVideoId);
        } else {
            showToast('Please upload a video first', 'warning');
        }
    });
}

async function handleFileUpload(file) {
    // Validate file type
    const validTypes = ['video/mp4', 'video/avi', 'video/mov', 'video/mkv', 'video/webm'];
    if (!validTypes.some(type => file.type.includes(type.split('/')[1]))) {
        showToast('Invalid file type. Please upload a video file.', 'error');
        return;
    }
    
    try {
        const result = await uploadVideo(file);
        state.uploadedVideoId = result.video_id;
    } catch (error) {
        console.error('Upload failed:', error);
    }
}

// ============================================
// Settings
// ============================================
function initSettings() {
    // Threshold sliders
    elements.thresholdSliders.forEach(slider => {
        slider.addEventListener('input', (e) => {
            const value = e.target.value;
            e.target.nextElementSibling.textContent = `${value}%`;
            
            const type = e.target.id.replace('threshold-', '');
            state.thresholds[type] = parseInt(value);
        });
    });
    
    // Save settings
    elements.saveSettings?.addEventListener('click', saveSettings);
    
    // API URL
    if (elements.apiUrl) {
        elements.apiUrl.value = CONFIG.apiUrl;
        elements.apiUrl.addEventListener('change', (e) => {
            CONFIG.apiUrl = e.target.value;
        });
    }
}

async function saveSettings() {
    try {
        await apiRequest('/api/thresholds', {
            method: 'PUT',
            body: JSON.stringify(state.thresholds)
        });
        showToast('Settings saved successfully!', 'success');
    } catch (error) {
        showToast('Failed to save settings', 'error');
    }
}

// ============================================
// Toast Notifications
// ============================================
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <span>${message}</span>
    `;
    
    elements.toastContainer?.appendChild(toast);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        toast.style.animation = 'toastSlide 0.3s ease reverse';
        setTimeout(() => toast.remove(), 300);
    }, 5000);
}

// ============================================
// Utility Functions
// ============================================
function formatType(type) {
    const types = {
        fighting: 'Fighting',
        smoking: 'Smoking',
        phone_usage: 'Phone Usage',
        loitering: 'Loitering',
        unsafe_posture: 'Unsafe Posture'
    };
    return types[type] || type;
}

function formatTimestamp(timestamp) {
    if (!timestamp) return 'N/A';
    const date = new Date(timestamp);
    return date.toLocaleString();
}

function getConfidenceLevel(confidence) {
    if (confidence >= 0.8) return 'high';
    if (confidence >= 0.6) return 'medium';
    return 'low';
}

function getRelativeTime(date) {
    const now = new Date();
    const diff = now - new Date(date);
    const minutes = Math.floor(diff / 60000);
    const hours = Math.floor(diff / 3600000);
    const days = Math.floor(diff / 86400000);
    
    if (minutes < 1) return 'Just now';
    if (minutes < 60) return `${minutes} minutes ago`;
    if (hours < 24) return `${hours} hours ago`;
    return `${days} days ago`;
}

function getEventIcon(type) {
    const icons = {
        fighting: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/></svg>',
        smoking: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 12H2v4h16v-4z"/><path d="M22 12v4"/></svg>',
        phone_usage: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="5" y="2" width="14" height="20" rx="2" ry="2"/><line x1="12" y1="18" x2="12.01" y2="18"/></svg>',
        loitering: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
        unsafe_posture: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="8.5" cy="7" r="4"/></svg>'
    };
    return icons[type] || icons.fighting;
}

function getMockEvents() {
    return [
        {
            id: '1',
            type: 'fighting',
            confidence: 0.92,
            timestamp: 154.5,
            created_at: new Date(Date.now() - 120000).toISOString(),
            reviewed: false,
            explanation: 'Physical altercation detected between two individuals. High motion intensity and aggressive postures observed.'
        },
        {
            id: '2',
            type: 'phone_usage',
            confidence: 0.78,
            timestamp: 342.1,
            created_at: new Date(Date.now() - 900000).toISOString(),
            reviewed: false,
            explanation: 'Person detected using mobile phone. Hand positioned near face with characteristic phone-viewing posture.'
        },
        {
            id: '3',
            type: 'smoking',
            confidence: 0.71,
            timestamp: 521.8,
            created_at: new Date(Date.now() - 3600000).toISOString(),
            reviewed: true,
            explanation: 'Smoking behavior detected. Hand near face with small object visible.'
        },
        {
            id: '4',
            type: 'loitering',
            confidence: 0.65,
            timestamp: 890.2,
            created_at: new Date(Date.now() - 7200000).toISOString(),
            reviewed: false,
            explanation: 'Suspicious loitering detected. Person remained stationary in area for extended period.'
        },
        {
            id: '5',
            type: 'unsafe_posture',
            confidence: 0.83,
            timestamp: 1024.6,
            created_at: new Date(Date.now() - 86400000).toISOString(),
            reviewed: true,
            explanation: 'Unsafe posture detected. Body inclination indicates potential fall or ergonomic issue.'
        }
    ];
}

function loadDashboardData() {
    loadStats();
    loadEvents(1);
    updateRecentEvents();
}

// ============================================
// Event Listeners
// ============================================
function initEventListeners() {
    // Modal close
    elements.modalClose?.addEventListener('click', closeEventModal);
    elements.eventModal?.querySelector('.modal-overlay')?.addEventListener('click', closeEventModal);
    
    // Filters
    elements.typeFilter?.addEventListener('change', () => loadEvents(1));
    elements.statusFilter?.addEventListener('change', () => loadEvents(1));
    
    // Pagination
    elements.prevPage?.addEventListener('click', () => {
        if (state.pagination.page > 1) {
            loadEvents(state.pagination.page - 1);
        }
    });
    
    elements.nextPage?.addEventListener('click', () => {
        if (state.pagination.page < state.pagination.totalPages) {
            loadEvents(state.pagination.page + 1);
        }
    });
    
    // Mark as reviewed
    elements.markReviewed?.addEventListener('click', async () => {
        if (state.selectedEvent) {
            try {
                await apiRequest(`/api/events/${state.selectedEvent.id}/review`, {
                    method: 'POST'
                });
                showToast('Event marked as reviewed', 'success');
                closeEventModal();
                loadEvents(state.pagination.page);
            } catch (error) {
                // Mock success for demo
                showToast('Event marked as reviewed', 'success');
                closeEventModal();
            }
        }
    });
    
    // Keyboard shortcuts
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            closeEventModal();
        }
    });
}

// ============================================
// Initialization
// ============================================
function init() {
    console.log('Initializing Surveillance Analytics Dashboard...');
    
    initNavigation();
    initUpload();
    initSettings();
    initEventListeners();
    
    // Load initial data
    loadDashboardData();
    
    // Set up auto-refresh
    setInterval(() => {
        if (state.currentPage === 'dashboard') {
            loadDashboardData();
        }
    }, CONFIG.refreshInterval);
    
    console.log('Dashboard initialized successfully');
}

// Make functions globally available
window.openEventModal = openEventModal;
window.closeEventModal = closeEventModal;

// Start application
document.addEventListener('DOMContentLoaded', init);
