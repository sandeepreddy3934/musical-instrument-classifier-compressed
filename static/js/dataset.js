// Dataset Explorer Logic & Visualizations
let distChart = null;
let datasetData = null;

document.addEventListener('DOMContentLoaded', () => {
    loadDatasetDetails();

    const searchInput = document.getElementById('classSearchInput');
    if (searchInput) {
        searchInput.addEventListener('input', (e) => {
            filterClassTable(e.target.value.toLowerCase());
        });
    }

    const refreshBtn = document.getElementById('btnRefreshDist');
    if (refreshBtn) {
        refreshBtn.addEventListener('click', loadDatasetDetails);
    }
});

async function loadDatasetDetails() {
    try {
        const res = await fetch('/api/dataset');
        const data = await res.json();
        if (!data.valid) {
            showToast(data.error || 'Failed to load dataset summary', 'danger');
            return;
        }

        datasetData = data;

        // Update headers and paths
        document.getElementById('datasetPathInput').value = data.dataset_dir;
        document.getElementById('dsTotalClasses').textContent = data.num_classes;
        document.getElementById('dsTotalImages').textContent = data.total_images.toLocaleString();
        document.getElementById('cntTrain').textContent = data.split_counts.train.toLocaleString();
        document.getElementById('cntVal').textContent = data.split_counts.val.toLocaleString();
        document.getElementById('cntTest').textContent = data.split_counts.test.toLocaleString();
        document.getElementById('dsTypeBadge').textContent = data.structure_type === 'split' ? 'Split Folders' : 'Flat Folders';

        renderClassDistributionChart(data);
        renderClassTable(data);
    } catch (e) {
        console.error('Dataset loading error:', e);
        showToast('Error connecting to backend API', 'danger');
    }
}

function renderClassDistributionChart(data) {
    const ctx = document.getElementById('classDistChart');
    if (!ctx) return;

    const labels = data.classes;
    const trainCounts = labels.map(c => data.class_counts[c]?.train || 0);
    const valCounts = labels.map(c => data.class_counts[c]?.val || 0);
    const testCounts = labels.map(c => data.class_counts[c]?.test || 0);

    if (distChart) {
        distChart.destroy();
    }

    distChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Train Set',
                    data: trainCounts,
                    backgroundColor: '#6366f1',
                    borderRadius: 4
                },
                {
                    label: 'Val Set',
                    data: valCounts,
                    backgroundColor: '#8b5cf6',
                    borderRadius: 4
                },
                {
                    label: 'Test Set',
                    data: testCounts,
                    backgroundColor: '#06b6d4',
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    stacked: true,
                    ticks: {
                        autoSkip: false,
                        maxRotation: 60,
                        minRotation: 45,
                        font: { size: 10 }
                    },
                    grid: { display: false }
                },
                y: {
                    stacked: true,
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Number of Images'
                    }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: { font: { weight: 'bold' } }
                },
                tooltip: {
                    mode: 'index',
                    intersect: false
                }
            }
        }
    });
}

function renderClassTable(data) {
    const tbody = document.getElementById('classTableBody');
    if (!tbody) return;

    tbody.innerHTML = '';
    data.classes.forEach((cls, idx) => {
        const counts = data.class_counts[cls] || { train: 0, val: 0, test: 0, total: 0 };
        const tr = document.createElement('tr');
        tr.className = 'class-row';
        tr.setAttribute('data-class-name', cls.toLowerCase());

        tr.innerHTML = `
            <td class="ps-4 fw-bold text-muted">${idx + 1}</td>
            <td>
                <div class="d-flex align-items-center gap-2">
                    <i class="fa-solid fa-music text-primary"></i>
                    <strong class="text-dark">${cls}</strong>
                </div>
            </td>
            <td class="text-center font-monospace">${counts.train}</td>
            <td class="text-center font-monospace">${counts.val}</td>
            <td class="text-center font-monospace">${counts.test}</td>
            <td class="text-center font-monospace fw-bold text-primary">${counts.total}</td>
            <td class="pe-4 text-center">
                <span class="badge bg-success-subtle text-success border border-success-subtle px-2 py-1">
                    <i class="fa-solid fa-check me-1"></i>Ready
                </span>
            </td>
        `;
        tbody.appendChild(tr);
    });
}

function filterClassTable(query) {
    const rows = document.querySelectorAll('.class-row');
    rows.forEach(row => {
        const name = row.getAttribute('data-class-name');
        if (!query || name.includes(query)) {
            row.style.display = '';
        } else {
            row.style.display = 'none';
        }
    });
}
