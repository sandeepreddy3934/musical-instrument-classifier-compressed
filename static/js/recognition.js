// Instrument Recognition, Visual Preprocessing & Feature Extraction
let currentFile = null;
let currentSample = null;

document.addEventListener('DOMContentLoaded', () => {
    initDropzone();
    initSampleChips();

    const btnPredict = document.getElementById('btnPredict');
    if (btnPredict) {
        btnPredict.addEventListener('click', runPrediction);
    }
});

function initDropzone() {
    const dropzone = document.getElementById('dropzoneBox');
    const fileInput = document.getElementById('fileInput');
    const btnBrowse = document.getElementById('btnBrowseFile');

    if (!dropzone || !fileInput) return;

    btnBrowse.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    dropzone.addEventListener('click', () => fileInput.click());

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('drag-over');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('drag-over');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('drag-over');
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleSelectedFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files && fileInput.files[0]) {
            handleSelectedFile(fileInput.files[0]);
        }
    });
}

function initSampleChips() {
    const chips = document.querySelectorAll('.sample-chip');
    chips.forEach(chip => {
        chip.addEventListener('click', () => {
            chips.forEach(c => c.classList.remove('active'));
            chip.classList.add('active');
            const sampleName = chip.getAttribute('data-sample');
            handleSelectedSample(sampleName);
        });
    });
}

function handleSelectedFile(file) {
    currentFile = file;
    currentSample = null;

    // Deselect sample chips
    document.querySelectorAll('.sample-chip').forEach(c => c.classList.remove('active'));

    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('imgPreviewOrig').src = e.target.result;
        document.getElementById('btnPredict').disabled = false;
        showToast('Image loaded. Ready to classify.', 'info');
    };
    reader.readAsDataURL(file);
}

function handleSelectedSample(sampleName) {
    currentSample = sampleName;
    currentFile = null;

    const sampleUrl = `/api/samples/${sampleName}`;
    document.getElementById('imgPreviewOrig').src = sampleUrl;
    document.getElementById('btnPredict').disabled = false;
    showToast(`Sample '${sampleName}' selected.`, 'info');
}

async function runPrediction() {
    const btnPredict = document.getElementById('btnPredict');
    btnPredict.disabled = true;
    btnPredict.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin me-2"></i> Analyzing &amp; Classifying...';

    const formData = new FormData();
    if (currentFile) {
        formData.append('image', currentFile);
    } else if (currentSample) {
        formData.append('sample', currentSample);
    } else {
        showToast('Please select or upload an image first.', 'warning');
        btnPredict.disabled = false;
        btnPredict.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles me-2"></i> Classify Instrument';
        return;
    }

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        const data = await res.json();
        if (!data.success) {
            showToast(data.error || 'Prediction failed', 'danger');
            btnPredict.disabled = false;
            btnPredict.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles me-2"></i> Classify Instrument';
            return;
        }

        renderPredictionResults(data);
        renderVisualPipeline(data);
        showToast('Classification & feature analysis complete!', 'success');
    } catch (e) {
        console.error('Prediction API error:', e);
        showToast('Network error during prediction', 'danger');
    } finally {
        btnPredict.disabled = false;
        btnPredict.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles me-2"></i> Classify Instrument';
    }
}

function renderPredictionResults(data) {
    const card = document.getElementById('predictionResultCard');
    card.style.display = 'block';

    document.getElementById('predClassName').textContent = data.predicted_class;
    document.getElementById('predConfidence').textContent = `${data.confidence}%`;
    document.getElementById('predConfidenceBadge').textContent = `${data.confidence}%`;

    const uncertaintyAlert = document.getElementById('uncertaintyAlert');
    if (data.is_uncertain) {
        uncertaintyAlert.style.display = 'block';
        document.getElementById('uncertaintyNote').textContent = data.uncertainty_note;
    } else {
        uncertaintyAlert.style.display = 'none';
    }

    const container = document.getElementById('topPredictionsContainer');
    container.innerHTML = '';

    (data.top3 || []).forEach(item => {
        const row = document.createElement('div');
        row.className = 'p-2 rounded bg-light border';
        row.innerHTML = `
            <div class="d-flex justify-content-between align-items-center mb-1">
                <span class="small fw-bold text-dark">
                    <span class="badge bg-secondary me-1">#${item.rank}</span> ${item.class}
                </span>
                <span class="font-monospace small fw-bold text-primary">${item.confidence}%</span>
            </div>
            <div class="progress" style="height: 6px;">
                <div class="progress-bar bg-primary" role="progressbar" style="width: ${item.confidence}%"></div>
            </div>
        `;
        container.appendChild(row);
    });

    card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function renderVisualPipeline(data) {
    if (data.enhanced_url) {
        document.getElementById('imgPreviewEnh').src = data.enhanced_url;
    }

    const vdata = data.visual_data;
    if (!vdata) return;

    // Segmentation views
    if (vdata.segmentation) {
        const seg = vdata.segmentation;
        if (seg.segmented_url) document.getElementById('imgPreviewSeg').src = seg.segmented_url;
        if (seg.overlay_url) document.getElementById('imgPreviewOverlay').src = seg.overlay_url;
        if (document.getElementById('metricCoverage')) {
            document.getElementById('metricCoverage').textContent = `${seg.coverage_percent}%`;
        }
        if (document.getElementById('metricContourArea')) {
            document.getElementById('metricContourArea').textContent = `${seg.contour_area} px²`;
        }
        if (document.getElementById('metricBoundingBox')) {
            document.getElementById('metricBoundingBox').textContent = JSON.stringify(seg.bounding_box);
        }
    }

    // Structural & HOG views
    if (vdata.features) {
        const feat = vdata.features;

        if (feat.structural) {
            if (feat.structural.edge_url) {
                document.getElementById('imgPreviewEdges').src = feat.structural.edge_url;
            }
            document.getElementById('featEdgeDensity').textContent = feat.structural.edge_density;
            document.getElementById('featCorners').textContent = feat.structural.corner_keypoint_count;
        }

        if (feat.hog) {
            if (feat.hog.hog_url) {
                document.getElementById('imgPreviewHog').src = feat.hog.hog_url;
            }
            document.getElementById('featHogEnergy').textContent = feat.hog.mean_energy;
        }

        // Shape metrics
        if (feat.shape) {
            document.getElementById('featCircularity').textContent = feat.shape.circularity;
            document.getElementById('featAspectRatio').textContent = feat.shape.aspect_ratio;
            document.getElementById('featSolidity').textContent = feat.shape.solidity;
            document.getElementById('featExtent').textContent = feat.shape.extent;
        }

        // Texture GLCM metrics
        if (feat.texture) {
            document.getElementById('featContrast').textContent = feat.texture.contrast;
            document.getElementById('featHomogeneity').textContent = feat.texture.homogeneity;
            document.getElementById('featEnergy').textContent = feat.texture.energy;
            document.getElementById('featEntropy').textContent = feat.texture.entropy;
        }
    }
}
