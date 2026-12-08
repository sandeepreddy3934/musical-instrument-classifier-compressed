// Training Dashboard Controller and Real-Time Charting
let accChart = null;
let lossChart = null;
let pollInterval = null;

document.addEventListener('DOMContentLoaded', () => {
    initCharts();
    fetchTrainingStatus();
    pollInterval = setInterval(fetchTrainingStatus, 1500);

    const btnStart = document.getElementById('btnStartTraining');
    const btnStop = document.getElementById('btnStopTraining');

    if (btnStart) {
        btnStart.addEventListener('click', handleStartTraining);
    }
    if (btnStop) {
        btnStop.addEventListener('click', handleStopTraining);
    }
});

function initCharts() {
    const accCtx = document.getElementById('accuracyChart');
    const lossCtx = document.getElementById('lossChart');

    if (accCtx) {
        accChart = new Chart(accCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Training Accuracy (%)',
                        data: [],
                        borderColor: '#10b981',
                        backgroundColor: 'rgba(16, 185, 129, 0.1)',
                        fill: true,
                        tension: 0.3
                    },
                    {
                        label: 'Validation Accuracy (%)',
                        data: [],
                        borderColor: '#6366f1',
                        backgroundColor: 'rgba(99, 102, 241, 0.1)',
                        fill: true,
                        tension: 0.3
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        title: { display: true, text: 'Accuracy (%)' }
                    },
                    x: {
                        title: { display: true, text: 'Epoch' }
                    }
                }
            }
        });
    }

    if (lossCtx) {
        lossChart = new Chart(lossCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Training Loss',
                        data: [],
                        borderColor: '#ef4444',
                        backgroundColor: 'rgba(239, 68, 68, 0.1)',
                        fill: true,
                        tension: 0.3
                    },
                    {
                        label: 'Validation Loss',
                        data: [],
                        borderColor: '#f59e0b',
                        backgroundColor: 'rgba(245, 158, 11, 0.1)',
                        fill: true,
                        tension: 0.3
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        title: { display: true, text: 'Cross-Entropy Loss' }
                    },
                    x: {
                        title: { display: true, text: 'Epoch' }
                    }
                }
            }
        });
    }
}

async function fetchTrainingStatus() {
    try {
        const res = await fetch('/api/train/status');
        if (!res.ok) return;
        const data = await res.json();

        // Update telemetry elements
        const btnStart = document.getElementById('btnStartTraining');
        const btnStop = document.getElementById('btnStopTraining');
        const pill = document.getElementById('trainingPill');
        const spinner = document.getElementById('spinnerIcon');

        document.getElementById('trainStatusMsg').textContent = data.status_message;
        document.getElementById('lblProgressPercent').textContent = `${data.progress_percent}%`;
        document.getElementById('progressBar').style.width = `${data.progress_percent}%`;

        document.getElementById('lblEpoch').textContent = `${data.current_epoch} / ${data.total_epochs}`;
        document.getElementById('lblBatch').textContent = `${data.current_batch} / ${data.total_batches}`;
        document.getElementById('lblLoss').textContent = data.current_loss.toFixed(4);
        document.getElementById('lblAcc').textContent = `${data.train_acc}%`;
        document.getElementById('lblValLoss').textContent = data.val_loss.toFixed(4);
        document.getElementById('lblBestValAcc').textContent = `${data.best_val_acc}%`;

        if (document.getElementById('lblHardwareDevice')) {
            document.getElementById('lblHardwareDevice').textContent = `Device: ${data.device.toUpperCase()}`;
        }

        if (data.is_training) {
            btnStart.disabled = true;
            btnStop.disabled = false;
            pill.className = 'badge bg-danger badge-pulse';
            pill.textContent = 'Training in Progress';
            spinner.style.display = 'inline-block';
        } else {
            btnStart.disabled = false;
            btnStop.disabled = true;
            pill.className = 'badge bg-success';
            pill.textContent = data.total_epochs > 0 ? 'Completed' : 'Idle';
            spinner.style.display = 'none';
        }

        // Update charts with history data
        if (data.history && data.history.epochs && data.history.epochs.length > 0) {
            updateCharts(data.history);
        }
    } catch (e) {
        console.warn('Training status poll error:', e);
    }
}

function updateCharts(history) {
    if (accChart) {
        accChart.data.labels = history.epochs;
        accChart.data.datasets[0].data = history.train_acc;
        accChart.data.datasets[1].data = history.val_acc;
        accChart.update('none');
    }
    if (lossChart) {
        lossChart.data.labels = history.epochs;
        lossChart.data.datasets[0].data = history.train_loss;
        lossChart.data.datasets[1].data = history.val_loss;
        lossChart.update('none');
    }
}

async function handleStartTraining() {
    const epochs = parseInt(document.getElementById('inputEpochs').value) || 5;
    const batchSize = parseInt(document.getElementById('inputBatchSize').value) || 32;
    const lr = parseFloat(document.getElementById('inputLR').value) || 0.001;

    try {
        const res = await fetch('/api/train/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ epochs, batch_size: batchSize, lr })
        });
        const data = await res.json();
        if (data.success) {
            showToast(data.message, 'success');
            fetchTrainingStatus();
        } else {
            showToast(data.message || 'Failed to start training', 'warning');
        }
    } catch (e) {
        showToast('Network error starting training', 'danger');
    }
}

async function handleStopTraining() {
    try {
        const res = await fetch('/api/train/stop', { method: 'POST' });
        const data = await res.json();
        showToast(data.message, 'info');
        fetchTrainingStatus();
    } catch (e) {
        showToast('Error stopping training', 'danger');
    }
}
