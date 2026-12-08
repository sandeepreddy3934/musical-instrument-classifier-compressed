// Main Application Utilities and Global State Monitor
document.addEventListener('DOMContentLoaded', () => {
    initSidebar();
    checkSystemStatus();
    // Poll system status every 8 seconds
    setInterval(checkSystemStatus, 8000);
});

function initSidebar() {
    const toggleBtn = document.getElementById('sidebarToggle');
    const sidebar = document.querySelector('.app-sidebar');

    if (toggleBtn && sidebar) {
        toggleBtn.addEventListener('click', () => {
            sidebar.classList.toggle('show');
        });

        // Close sidebar on click outside on mobile
        document.addEventListener('click', (e) => {
            if (window.innerWidth < 992 && !sidebar.contains(e.target) && !toggleBtn.contains(e.target)) {
                sidebar.classList.remove('show');
            }
        });
    }
}

async function checkSystemStatus() {
    try {
        const res = await fetch('/api/status');
        if (!res.ok) return;
        const data = await res.json();

        // Update sidebar
        const indicator = document.getElementById('sysIndicator');
        const modelStatus = document.getElementById('sysModelStatus');
        const deviceStatus = document.getElementById('sysDeviceStatus');
        const navBadge = document.getElementById('navTrainingBadge');

        if (modelStatus) {
            if (data.model_loaded) {
                modelStatus.textContent = `Model: ${data.num_classes} Classes`;
                if (indicator) {
                    indicator.className = 'status-indicator-dot online';
                }
            } else {
                modelStatus.textContent = 'Model: Not Trained';
                if (indicator) {
                    indicator.className = 'status-indicator-dot offline';
                }
            }
        }

        if (deviceStatus) {
            deviceStatus.textContent = `Device: ${data.device.toUpperCase()}`;
        }

        if (navBadge) {
            navBadge.style.display = data.is_training ? 'inline-block' : 'none';
        }
    } catch (e) {
        console.warn('System status check error:', e);
    }
}

function showToast(message, type = 'info') {
    let container = document.getElementById('toastContainer');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toastContainer';
        container.style.position = 'fixed';
        container.style.bottom = '24px';
        container.style.right = '24px';
        container.style.zIndex = '9999';
        container.style.display = 'flex';
        container.style.flexDirection = 'column';
        container.style.gap = '10px';
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    const bgClass = type === 'success' ? 'bg-success text-white' :
                    type === 'danger' ? 'bg-danger text-white' :
                    type === 'warning' ? 'bg-warning text-dark' : 'bg-primary text-white';

    toast.className = `p-3 rounded-3 shadow-lg ${bgClass}`;
    toast.style.minWidth = '280px';
    toast.style.transition = 'all 0.3s ease';
    toast.innerHTML = `<div class="d-flex align-items-center justify-content-between">
        <span>${message}</span>
        <button type="button" class="btn-close ${type !== 'warning' ? 'btn-close-white' : ''} ms-2 btn-sm"></button>
    </div>`;

    toast.querySelector('.btn-close').onclick = () => toast.remove();
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}
