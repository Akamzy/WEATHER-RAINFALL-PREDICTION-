// Tab switching
function showTab(tabName) {
    // Hide all tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Remove active class from all buttons
    document.querySelectorAll('.tab-button').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Show selected tab
    document.getElementById(tabName).classList.add('active');
    
    // Add active class to clicked button
    event.target.classList.add('active');
}

// Medical Charges Model
async function trainMedicalModel() {
    const statusDiv = document.getElementById('medical-training-status');
    statusDiv.innerHTML = '<span class="loading"></span> Training model...';
    statusDiv.className = 'status info';
    
    try {
        const response = await fetch('/api/train/medical', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const data = await response.json();
        
        if (data.success) {
            statusDiv.innerHTML = `✓ Trained! Train RMSE: ${data.results.train_rmse.toFixed(2)}, Test RMSE: ${data.results.test_rmse.toFixed(2)}`;
            statusDiv.className = 'status success';
        } else {
            statusDiv.innerHTML = `✗ Error: ${data.error}`;
            statusDiv.className = 'status error';
        }
    } catch (error) {
        statusDiv.innerHTML = `✗ Error: ${error.message}`;
        statusDiv.className = 'status error';
    }
}

async function predictMedical(event) {
    event.preventDefault();
    const resultDiv = document.getElementById('medical-result');
    resultDiv.innerHTML = '<span class="loading"></span> Predicting...';
    resultDiv.className = 'result show';
    
    const formData = {
        age: parseFloat(document.getElementById('age').value),
        bmi: parseFloat(document.getElementById('bmi').value),
        children: parseInt(document.getElementById('children').value),
        smoker: document.getElementById('smoker').value,
        sex: document.getElementById('sex').value,
        region: document.getElementById('region').value
    };
    
    try {
        const response = await fetch('/api/predict/medical', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        if (data.success) {
            resultDiv.innerHTML = `
                <h3>Prediction Result</h3>
                <p class="prediction">Estimated Charges: $${data.prediction.toFixed(2)}</p>
            `;
        } else {
            resultDiv.innerHTML = `<h3>Error</h3><p>${data.error}</p>`;
        }
    } catch (error) {
        resultDiv.innerHTML = `<h3>Error</h3><p>${error.message}</p>`;
    }
}

// Rain Prediction Logistic Regression
async function trainRainLogistic() {
    const statusDiv = document.getElementById('rain-logistic-training-status');
    statusDiv.innerHTML = '<span class="loading"></span> Training model...';
    statusDiv.className = 'status info';
    
    try {
        const response = await fetch('/api/train/rain/logistic', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const data = await response.json();
        
        if (data.success) {
            statusDiv.innerHTML = `✓ Trained! Train: ${(data.results.train_accuracy * 100).toFixed(2)}%, Test: ${(data.results.test_accuracy * 100).toFixed(2)}%`;
            statusDiv.className = 'status success';
        } else {
            statusDiv.innerHTML = `✗ Error: ${data.error}`;
            statusDiv.className = 'status error';
        }
    } catch (error) {
        statusDiv.innerHTML = `✗ Error: ${error.message}`;
        statusDiv.className = 'status error';
    }
}

async function predictRainLogistic(event) {
    event.preventDefault();
    const resultDiv = document.getElementById('rain-logistic-result');
    resultDiv.innerHTML = '<span class="loading"></span> Predicting...';
    resultDiv.className = 'result show';
    
    const form = document.getElementById('rain-logistic-form');
    const formData = {};
    
    // Collect all form inputs
    Array.from(form.elements).forEach(element => {
        if (element.name && element.value) {
            const value = element.type === 'number' ? parseFloat(element.value) : element.value;
            formData[element.name] = value;
        }
    });
    
    try {
        const response = await fetch('/api/predict/rain/logistic', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        if (data.success) {
            const prediction = data.prediction === 'Yes' ? 'Yes, it will rain' : 'No, it will not rain';
            resultDiv.innerHTML = `
                <h3>Prediction Result</h3>
                <p class="prediction">${prediction}</p>
                <div class="probability">
                    <div class="probability-item">
                        <div class="label">No Rain</div>
                        <div class="value">${(data.probability_no_rain * 100).toFixed(2)}%</div>
                    </div>
                    <div class="probability-item">
                        <div class="label">Rain</div>
                        <div class="value">${(data.probability_rain * 100).toFixed(2)}%</div>
                    </div>
                </div>
            `;
        } else {
            resultDiv.innerHTML = `<h3>Error</h3><p>${data.error}</p>`;
        }
    } catch (error) {
        resultDiv.innerHTML = `<h3>Error</h3><p>${error.message}</p>`;
    }
}

// Rain Prediction Decision Tree
async function trainRainTree() {
    const statusDiv = document.getElementById('rain-tree-training-status');
    statusDiv.innerHTML = '<span class="loading"></span> Training model...';
    statusDiv.className = 'status info';
    
    const modelType = document.getElementById('model-type').value;
    const maxDepth = parseInt(document.getElementById('max-depth').value);
    
    try {
        const response = await fetch('/api/train/rain/tree', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                model_type: modelType,
                max_depth: maxDepth
            })
        });
        
        const data = await response.json();
        
        if (data.success) {
            statusDiv.innerHTML = `✓ Trained! Train: ${(data.results.train_accuracy * 100).toFixed(2)}%, Test: ${(data.results.test_accuracy * 100).toFixed(2)}%`;
            statusDiv.className = 'status success';
        } else {
            statusDiv.innerHTML = `✗ Error: ${data.error}`;
            statusDiv.className = 'status error';
        }
    } catch (error) {
        statusDiv.innerHTML = `✗ Error: ${error.message}`;
        statusDiv.className = 'status error';
    }
}

async function predictRainTree(event) {
    event.preventDefault();
    const resultDiv = document.getElementById('rain-tree-result');
    resultDiv.innerHTML = '<span class="loading"></span> Predicting...';
    resultDiv.className = 'result show';
    
    const form = document.getElementById('rain-tree-form');
    const formData = {};
    
    // Collect all form inputs
    Array.from(form.elements).forEach(element => {
        if (element.name && element.value) {
            const value = element.type === 'number' ? parseFloat(element.value) : element.value;
            formData[element.name] = value;
        }
    });
    
    try {
        const response = await fetch('/api/predict/rain/tree', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        if (data.success) {
            const prediction = data.prediction === 'Yes' ? 'Yes, it will rain' : 'No, it will not rain';
            resultDiv.innerHTML = `
                <h3>Prediction Result</h3>
                <p class="prediction">${prediction}</p>
                <div class="probability">
                    <div class="probability-item">
                        <div class="label">No Rain</div>
                        <div class="value">${(data.probability_no_rain * 100).toFixed(2)}%</div>
                    </div>
                    <div class="probability-item">
                        <div class="label">Rain</div>
                        <div class="value">${(data.probability_rain * 100).toFixed(2)}%</div>
                    </div>
                </div>
            `;
        } else {
            resultDiv.innerHTML = `<h3>Error</h3><p>${data.error}</p>`;
        }
    } catch (error) {
        resultDiv.innerHTML = `<h3>Error</h3><p>${error.message}</p>`;
    }
}

