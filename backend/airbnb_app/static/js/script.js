// Store prediction history
let predictionHistory = [];

// Show model information when radio buttons are selected
document.getElementById('randomforest').addEventListener('change', function() {
    document.getElementById('randomforest-info').classList.remove('hidden');
    document.getElementById('adaboost-info').classList.add('hidden');
});

document.getElementById('adaboost').addEventListener('change', function() {
    document.getElementById('adaboost-info').classList.remove('hidden');
    document.getElementById('randomforest-info').classList.add('hidden');
});

// Form submission handler
document.getElementById('predictForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // Show loading indicator
    document.getElementById('loading').classList.remove('hidden');
    document.getElementById('result').classList.remove('show');
    
    try {
        const formData = new FormData(e.target);
        // Add CSRF token to form data
        const csrfToken = document.querySelector('[name=csrfmiddlewaretoken]').value;
        formData.append('csrfmiddlewaretoken', csrfToken);
        
        const response = await fetch('/predict/', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        // Hide loading indicator
        document.getElementById('loading').classList.add('hidden');
        
        const resultElement = document.getElementById('result');
        if (response.ok && result.predicted_price) {
            resultElement.innerText = `💰 Predicted Price per Night: $${result.predicted_price}`;
            resultElement.className = 'show';
            
            // Add to history
            addToHistory(formData, result.predicted_price);
        } else {
            resultElement.innerText = `Error: ${result.error || 'Prediction failed'}
Please check your inputs and try again.`;
            resultElement.className = 'show error';
        }
    } catch (error) {
        // Hide loading indicator
        document.getElementById('loading').classList.add('hidden');
        
        const resultElement = document.getElementById('result');
        resultElement.innerText = `Error: ${error.message}
Please check your connection and try again.`;
        resultElement.className = 'show error';
    }
});

// Add prediction to history
function addToHistory(formData, predictedPrice) {
    const model = formData.get('model_choice') === 'randomforest' ? 'Random Forest' : 'AdaBoost';
    const historyItem = {
        bedrooms: formData.get('bedrooms'),
        bathrooms: formData.get('bathrooms'),
        accommodates: formData.get('accommodates'),
        availability: formData.get('availability_365'),
        reviews: formData.get('number_of_reviews'),
        roomType: formData.get('room_type'),
        neighbourhood: formData.get('neighbourhood_cleansed'),
        model: model,
        price: predictedPrice,
        timestamp: new Date().toLocaleString()
    };
    
    predictionHistory.unshift(historyItem);
    
    // Keep only the last 5 predictions
    if (predictionHistory.length > 5) {
        predictionHistory.pop();
    }
    
    updateHistoryDisplay();
}

// Update history display
function updateHistoryDisplay() {
    const historyElement = document.getElementById('history');
    const historyList = document.getElementById('history-list');
    
    if (predictionHistory.length > 0) {
        historyElement.classList.remove('hidden');
        historyList.innerHTML = '';
        
        predictionHistory.forEach((item, index) => {
            const listItem = document.createElement('li');
            listItem.innerHTML = `
                <div>
                    <strong>$${item.price}</strong> - ${item.model}
                    <br>
                    <small>${item.bedrooms} bed, ${item.bathrooms} bath, ${item.accommodates} guests</small>
                </div>
                <div>
                    <small>${item.timestamp}</small>
                </div>
            `;
            historyList.appendChild(listItem);
        });
    }
}

// Input validation and guidance
function setupInputGuidance() {
    const inputs = document.querySelectorAll('input, select');
    
    inputs.forEach(input => {
        input.addEventListener('focus', function() {
            const label = document.querySelector(`label[for="${this.id}"]`);
            if (label) {
                const helpText = label.querySelector('.help-icon');
                if (helpText) {
                    // In a real implementation, you might show a tooltip or help text
                    console.log(helpText.title);
                }
            }
        });
        
        // Add real-time validation
        input.addEventListener('input', function() {
            validateInput(this);
        });
    });
}

// Validate individual input
function validateInput(input) {
    if (input.type === 'number') {
        const value = parseFloat(input.value);
        const min = parseFloat(input.min);
        const max = parseFloat(input.max);
        
        if (isNaN(value)) {
            input.setCustomValidity('Please enter a valid number');
        } else if (min !== undefined && value < min) {
            input.setCustomValidity(`Value must be at least ${min}`);
        } else if (max !== undefined && value > max) {
            input.setCustomValidity(`Value must be no more than ${max}`);
        } else {
            input.setCustomValidity('');
        }
    }
}

// Initialize when page loads
document.addEventListener('DOMContentLoaded', function() {
    console.log('DOM content loaded');
    setupInputGuidance();
    
    // Add event listener for analytics button
    const analyticsButton = document.getElementById('loadAnalytics');
    console.log('Analytics button element:', analyticsButton);
    if (analyticsButton) {
        analyticsButton.addEventListener('click', loadAnalytics);
        console.log('Analytics button event listener added');
    } else {
        console.error('Analytics button not found in DOM');
    }
});

// Function to load and display analytics
async function loadAnalytics() {
    try {
        // Show loading state
        const analyticsButton = document.getElementById('loadAnalytics');
        if (!analyticsButton) {
            console.error('Analytics button not found');
            return;
        }
        
        // Debug: Check if chart containers exist
        const featureChart = document.getElementById('featureImportanceChart');
        const modelChart = document.getElementById('modelPerformanceChart');
        const priceChart = document.getElementById('priceDistributionChart');
        
        console.log('Chart containers:', { featureChart, modelChart, priceChart });
        
        if (!featureChart || !modelChart || !priceChart) {
            console.error('One or more chart containers not found');
            return;
        }
        
        const originalText = analyticsButton.textContent;
        analyticsButton.textContent = 'Loading...';
        analyticsButton.disabled = true;
        
        // Fetch analytics data from the server
        const response = await fetch('/analytics/');
        const data = await response.json();
        
        console.log('Analytics data received:', data);
        
        // Get or create analytics message area
        let msgEl = document.getElementById('analyticsMessage');
        if (!msgEl) {
            msgEl = document.createElement('div');
            msgEl.id = 'analyticsMessage';
            msgEl.style.marginTop = '10px';
            msgEl.style.color = '#c0392b';
            if (analyticsButton.parentNode) {
                analyticsButton.parentNode.insertBefore(msgEl, analyticsButton.nextSibling);
            }
        }

        if (response.ok && data) {
            // Ensure required data exists
            if (data.feature_importance && data.model_performance && data.price_distribution) {
                // Validate feature importance data
                if (data.feature_importance.labels && data.feature_importance.values && 
                    data.feature_importance.labels.length === data.feature_importance.values.length) {
                    // Render charts
                    try {
                        renderFeatureImportanceChart(data.feature_importance);
                        renderModelPerformanceChart(data.model_performance);
                        renderPriceDistributionChart(data.price_distribution);

                        // If server returned a warning, show it to the user
                        if (data.warning) {
                            msgEl.textContent = data.warning;
                            msgEl.style.color = '#e67e22';
                        } else {
                            msgEl.textContent = '';
                        }

                        // Hide the button after loading
                        analyticsButton.style.display = 'none';
                    } catch (chartError) {
                        console.error('Error rendering charts:', chartError);
                        msgEl.textContent = 'Error rendering charts: ' + chartError.message;
                    }
                } else {
                    msgEl.textContent = 'Invalid feature importance data: mismatched labels and values.';
                    console.error('Invalid feature importance data:', data.feature_importance);
                }
            } else {
                msgEl.textContent = 'Incomplete analytics data received from server.';
                console.error('Incomplete data:', data);
            }
        } else {
            const errMsg = data && data.error ? data.error : 'Failed to load analytics data';
            console.error('Failed to load analytics data:', errMsg);
            msgEl.textContent = errMsg;
        }

        // Restore button state
        analyticsButton.textContent = originalText;
        analyticsButton.disabled = false;
    } catch (error) {
        console.error('Error loading analytics:', error);

        // Show an error message in the UI near the analytics button
        const analyticsButton = document.getElementById('loadAnalytics');
        let msgEl = document.getElementById('analyticsMessage');
        if (!msgEl && analyticsButton) {
            msgEl = document.createElement('div');
            msgEl.id = 'analyticsMessage';
            msgEl.style.marginTop = '10px';
            msgEl.style.color = '#c0392b';
            if (analyticsButton.parentNode) {
                analyticsButton.parentNode.insertBefore(msgEl, analyticsButton.nextSibling);
            }
        }
        if (msgEl) {
            msgEl.textContent = 'Error loading analytics. Check server logs or network and try again.';
            msgEl.style.color = '#c0392b';
        }

        // Restore button state
        if (analyticsButton) {
            analyticsButton.textContent = 'Load Analytics';
            analyticsButton.disabled = false;
        }
    }
}

// Render feature importance chart
function renderFeatureImportanceChart(data) {
    try {
        console.log('Rendering feature importance chart with data:', data);
        const ctx = document.getElementById('featureImportanceChart').getContext('2d');
        
        // Destroy existing chart if it exists
        if (window.featureImportanceChart && typeof window.featureImportanceChart === 'object') {
            if (typeof window.featureImportanceChart.destroy === 'function') {
                window.featureImportanceChart.destroy();
            } else {
                console.warn('featureImportanceChart.destroy is not a function, deleting object');
                delete window.featureImportanceChart;
            }
        }
        
        // Ensure we have the right number of colors for the data
        const backgroundColors = [
            'rgba(255, 99, 132, 0.7)',
            'rgba(54, 162, 235, 0.7)',
            'rgba(255, 205, 86, 0.7)',
            'rgba(75, 192, 192, 0.7)',
            'rgba(153, 102, 255, 0.7)',
            'rgba(255, 159, 64, 0.7)',
            'rgba(199, 199, 199, 0.7)',
            'rgba(255, 99, 132, 0.7)',
            'rgba(54, 162, 235, 0.7)',
            'rgba(255, 205, 86, 0.7)',
            'rgba(75, 192, 192, 0.7)',
            'rgba(153, 102, 255, 0.7)',
            'rgba(255, 159, 64, 0.7)',
            'rgba(199, 199, 199, 0.7)'
        ];
        
        const borderColors = [
            'rgba(255, 99, 132, 1)',
            'rgba(54, 162, 235, 1)',
            'rgba(255, 205, 86, 1)',
            'rgba(75, 192, 192, 1)',
            'rgba(153, 102, 255, 1)',
            'rgba(255, 159, 64, 1)',
            'rgba(199, 199, 199, 1)',
            'rgba(255, 99, 132, 1)',
            'rgba(54, 162, 235, 1)',
            'rgba(255, 205, 86, 1)',
            'rgba(75, 192, 192, 1)',
            'rgba(153, 102, 255, 1)',
            'rgba(255, 159, 64, 1)',
            'rgba(199, 199, 199, 1)'
        ];
        
        const chart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.labels,
                datasets: [{
                    label: 'Feature Importance',
                    data: data.values,
                    backgroundColor: backgroundColors.slice(0, data.labels.length),
                    borderColor: borderColors.slice(0, data.labels.length),
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: 'Importance Score'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Features'
                        }
                    }
                },
                plugins: {
                    title: {
                        display: true,
                        text: 'Feature Importance (Random Forest)'
                    }
                }
            }
        });
            
        // Store chart in window object
        window.featureImportanceChart = chart;
        
        console.log('Feature importance chart rendered successfully');
    } catch (error) {
        console.error('Error rendering feature importance chart:', error);
        throw error;
    }
}

// Render model performance chart
function renderModelPerformanceChart(data) {
    try {
        console.log('Rendering model performance chart with data:', data);
        const ctx = document.getElementById('modelPerformanceChart').getContext('2d');
        
        // Destroy existing chart if it exists
        if (window.modelPerformanceChart && typeof window.modelPerformanceChart === 'object') {
            if (typeof window.modelPerformanceChart.destroy === 'function') {
                window.modelPerformanceChart.destroy();
            } else {
                console.warn('modelPerformanceChart.destroy is not a function, deleting object');
                delete window.modelPerformanceChart;
            }
        }
        
        const chart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: ['Random Forest', 'AdaBoost'],
                datasets: [
                    {
                        label: 'R² Score',
                        data: [data.random_forest.r2_score, data.ada_boost.r2_score],
                        backgroundColor: [
                            'rgba(54, 162, 235, 0.7)',
                            'rgba(255, 99, 132, 0.7)'
                        ],
                        borderColor: [
                            'rgba(54, 162, 235, 1)',
                            'rgba(255, 99, 132, 1)'
                        ],
                        borderWidth: 1
                    },
                    {
                        label: 'MAE',
                        data: [data.random_forest.mae, data.ada_boost.mae],
                        backgroundColor: [
                            'rgba(75, 192, 192, 0.7)',
                            'rgba(255, 205, 86, 0.7)'
                        ],
                        borderColor: [
                            'rgba(75, 192, 192, 1)',
                            'rgba(255, 205, 86, 1)'
                        ],
                        borderWidth: 1
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: 'Score'
                        }
                    }
                },
                plugins: {
                    title: {
                        display: true,
                        text: 'Model Performance Comparison'
                    }
                }
            }
        });
            
        // Store chart in window object
        window.modelPerformanceChart = chart;
        
        console.log('Model performance chart rendered successfully');
    } catch (error) {
        console.error('Error rendering model performance chart:', error);
        throw error;
    }
}

// Render price distribution chart
function renderPriceDistributionChart(data) {
    try {
        console.log('Rendering price distribution chart with data:', data);
        const ctx = document.getElementById('priceDistributionChart').getContext('2d');
        
        // Destroy existing chart if it exists
        if (window.priceDistributionChart && typeof window.priceDistributionChart === 'object') {
            if (typeof window.priceDistributionChart.destroy === 'function') {
                window.priceDistributionChart.destroy();
            } else {
                console.warn('priceDistributionChart.destroy is not a function, deleting object');
                delete window.priceDistributionChart;
            }
        }
        
        const chart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: data.price_ranges,
                datasets: [{
                    label: 'Price Distribution',
                    data: data.counts,
                    borderColor: 'rgba(153, 102, 255, 1)',
                    backgroundColor: 'rgba(153, 102, 255, 0.2)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: 'Number of Listings'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Price Ranges ($)'
                        }
                    }
                },
                plugins: {
                    title: {
                        display: true,
                        text: 'Price Distribution'
                    }
                }
            }
        });
            
        // Store chart in window object
        window.priceDistributionChart = chart;
        
        console.log('Price distribution chart rendered successfully');
    } catch (error) {
        console.error('Error rendering price distribution chart:', error);
        throw error;
    }
}

// Helper function to get CSRF token
function getCookie(name) {
    let cookieValue = null;
    if (document.cookie && document.cookie !== '') {
        const cookies = document.cookie.split(';');
        for (let i = 0; i < cookies.length; i++) {
            const cookie = cookies[i].trim();
            if (cookie.substring(0, name.length + 1) === (name + '=')) {
                cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
                break;
            }
        }
    }
    return cookieValue;
}