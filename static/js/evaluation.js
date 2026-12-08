// Model Evaluation Dashboard Controller
let evalAccChart = null;
let evalLossChart = null;
let perClassF1Chart = null;
let evalDataCache = null;

document.addEventListener('DOMContentLoaded', () => {
    loadEvaluationData();

    const searchInput = document.getElementById('evalSearchClass');
    if (searchInput) {
        searchInput.addEventListener('input', (e) => {
            filterReportTable(e.target.value.toLowerCase());
        });
    }

    const btnReEval = document.getElementById('btnReEvaluate');
    if (btnReEval) {
        btnReEval.addEventListener('click', handleReEvaluate);
    }
});

async function loadEvaluationData() {
    try {
        const [evalRes, trainRes] = await Promise.all([
            fetch('/api/evaluation'),
            fetch('/api/train/status')
        ]);

        if (evalRes.ok) {
            const data = await evalRes.json();
            evalDataCache = data;
            renderOverallMetrics(data.overall);
            renderPerClassF1Chart(data);
            renderConfusionMatrix(data);
            renderClassificationReport(data);
        }

        if (trainRes.ok) {
            const trainData = await trainRes.json();
            if (trainData.history && trainData.history.epochs && trainData.history.epochs.length > 0) {
                renderHistoryCharts(trainData.history);
            }
        }
    } catch (e) {
        console.error('Evaluation loading error:', e);
        showToast('Error loading evaluation metrics', 'danger');
    }
}

function renderOverallMetrics(overall) {
    if (!overall) return;
    document.getElementById('evalTestAcc').textContent = `${overall.test_accuracy}%`;
    document.getElementById('evalTop3Acc').textContent = `${overall.top3_accuracy}%`;
    document.getElementById('evalF1Macro').textContent = `${overall.f1_macro}%`;
    document.getElementById('evalTestSamples').textContent = overall.total_test_samples;

    document.getElementById('evalPrecMacro').textContent = `${overall.precision_macro}%`;
    document.getElementById('evalRecMacro').textContent = `${overall.recall_macro}%`;
    document.getElementById('evalPrecWeighted').textContent = `${overall.precision_weighted}%`;
    document.getElementById('evalF1Weighted').textContent = `${overall.f1_weighted}%`;
}

function renderHistoryCharts(history) {
    const accCtx = document.getElementById('evalAccChart');
    const lossCtx = document.getElementById('evalLossChart');

    if (accCtx) {
        if (evalAccChart) evalAccChart.destroy();
        evalAccChart = new Chart(accCtx, {
            type: 'line',
            data: {
                labels: history.epochs,
                datasets: [
                    {
                        label: 'Train Accuracy (%)',
                        data: history.train_acc,
                        borderColor: '#10b981',
                        backgroundColor: 'rgba(16, 185, 129, 0.1)',
                        fill: true,
                        tension: 0.3
                    },
                    {
                        label: 'Val Accuracy (%)',
                        data: history.val_acc,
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
                    y: { beginAtZero: true, max: 100, title: { display: true, text: 'Accuracy (%)' } }
                }
            }
        });
    }

    if (lossCtx) {
        if (evalLossChart) evalLossChart.destroy();
        evalLossChart = new Chart(lossCtx, {
            type: 'line',
            data: {
                labels: history.epochs,
                datasets: [
                    {
                        label: 'Train Loss',
                        data: history.train_loss,
                        borderColor: '#ef4444',
                        backgroundColor: 'rgba(239, 68, 68, 0.1)',
                        fill: true,
                        tension: 0.3
                    },
                    {
                        label: 'Val Loss',
                        data: history.val_loss,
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
                    y: { beginAtZero: true, title: { display: true, text: 'Loss' } }
                }
            }
        });
    }
}

function renderPerClassF1Chart(data) {
    const ctx = document.getElementById('perClassF1Chart');
    if (!ctx) return;

    const classes = data.classes;
    const f1Scores = classes.map(c => ((data.per_class[c]?.f1_score || 0) * 100.0).toFixed(1));

    if (perClassF1Chart) perClassF1Chart.destroy();

    perClassF1Chart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: classes,
            datasets: [{
                label: 'F1-Score (%)',
                data: f1Scores,
                backgroundColor: '#6366f1',
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    ticks: { autoSkip: false, maxRotation: 60, minRotation: 45, font: { size: 10 } },
                    grid: { display: false }
                },
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: { display: true, text: 'F1-Score (%)' }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}

function renderConfusionMatrix(data) {
    const thead = document.getElementById('cmThead');
    const tbody = document.getElementById('cmTbody');
    if (!thead || !tbody) return;

    const classes = data.classes;
    const cm = data.confusion_matrix;

    // Header row
    let headerHtml = '<tr><th class="bg-dark text-white">Actual \\ Pred</th>';
    classes.forEach(c => {
        headerHtml += `<th title="${c}">${c.slice(0, 3)}</th>`;
    });
    headerHtml += '</tr>';
    thead.innerHTML = headerHtml;

    // Data rows
    let bodyHtml = '';
    classes.forEach((actualClass, rowIdx) => {
        bodyHtml += `<tr><th class="text-nowrap text-start bg-light" title="${actualClass}">${actualClass}</th>`;
        const row = cm[rowIdx] || [];
        row.forEach((val, colIdx) => {
            let cellClass = 'matrix-cell-zero';
            if (rowIdx === colIdx && val > 0) {
                cellClass = val >= 5 ? 'matrix-cell-high' : 'matrix-cell-med';
            } else if (val > 0) {
                cellClass = 'bg-danger text-white fw-bold';
            }
            bodyHtml += `<td class="${cellClass}" title="Actual: ${actualClass}, Predicted: ${classes[colIdx]}, Count: ${val}">${val}</td>`;
        });
        bodyHtml += '</tr>';
    });
    tbody.innerHTML = bodyHtml;
}

function renderClassificationReport(data) {
    const tbody = document.getElementById('reportTableBody');
    if (!tbody) return;

    tbody.innerHTML = '';
    data.classes.forEach((cls, idx) => {
        const item = data.per_class[cls] || { precision: 0, recall: 0, f1_score: 0, support: 0 };
        const f1Percent = (item.f1_score * 100).toFixed(1);
        const tr = document.createElement('tr');
        tr.className = 'report-row';
        tr.setAttribute('data-class-name', cls.toLowerCase());

        tr.innerHTML = `
            <td class="ps-4 fw-bold text-muted">${idx}</td>
            <td><strong>${cls}</strong></td>
            <td class="text-center font-monospace">${(item.precision * 100).toFixed(1)}%</td>
            <td class="text-center font-monospace">${(item.recall * 100).toFixed(1)}%</td>
            <td class="text-center font-monospace fw-bold text-primary">${f1Percent}%</td>
            <td class="text-center font-monospace">${item.support}</td>
            <td class="pe-4 text-center" style="width: 140px;">
                <div class="progress" style="height: 8px;">
                    <div class="progress-bar ${f1Percent >= 90 ? 'bg-success' : 'bg-warning'}" style="width: ${f1Percent}%"></div>
                </div>
            </td>
        `;
        tbody.appendChild(tr);
    });
}

function filterReportTable(query) {
    const rows = document.querySelectorAll('.report-row');
    rows.forEach(r => {
        const name = r.getAttribute('data-class-name');
        r.style.display = (!query || name.includes(query)) ? '' : 'none';
    });
}

async function handleReEvaluate() {
    const btn = document.getElementById('btnReEvaluate');
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin me-1"></i> Evaluating...';

    try {
        const res = await fetch('/api/evaluation/run', { method: 'POST' });
        const data = await res.json();
        if (data.success) {
            showToast('Evaluation re-computed successfully!', 'success');
            loadEvaluationData();
        } else {
            showToast(data.error || 'Evaluation failed', 'danger');
        }
    } catch (e) {
        showToast('Network error during evaluation', 'danger');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-arrows-rotate me-1"></i> Re-Evaluate Test Set';
    }
}
