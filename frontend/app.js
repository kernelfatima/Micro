const stateSelect = document.getElementById('state-select');
const forecastBtn = document.getElementById('forecast-btn');
const loadingState = document.getElementById('loading-state');
const errorState = document.getElementById('error-state');
const errorMsg = document.getElementById('error-msg');
const resultsDashboard = document.getElementById('results-dashboard');
const bestModelDisplay = document.getElementById('best-model-display');

let forecastChartInstance = null;

// The 43 states available in the dataset (Hardcoded for immediate UI rendering)
const usStates = [
    "Alabama", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Georgia", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Kentucky", "Louisiana", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina",
    "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island",
    "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Virginia",
    "Washington", "Wisconsin"
];

// Populate dropdown menu
usStates.forEach(state => {
    const option = document.createElement('option');
    option.value = state;
    option.textContent = state;
    stateSelect.appendChild(option);
});

// Primary Button Click Event
forecastBtn.addEventListener('click', async () => {
    const selectedState = stateSelect.value;
    
    if (!selectedState) {
        showError("Please select a state first.");
        return;
    }

    hideAll();
    loadingState.classList.remove('hidden');

    try {
        // Fetch data from FastAPI backend
        const response = await fetch(`http://127.0.0.1:8000/forecast?state=${encodeURIComponent(selectedState)}`);
        
        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || `Server error: ${response.status}`);
        }

        const data = await response.json();
        renderDashboard(data);

    } catch (err) {
        showError(err.message);
    }
});

function renderDashboard(data) {
    hideAll();
    resultsDashboard.classList.remove('hidden');
    resultsDashboard.classList.add('fade-in');

    // Update Model Display Card
    bestModelDisplay.textContent = data.best_model;

    // Extract axes for chart
    const dates = data.next_8_weeks_forecast.map(item => item.date);
    const sales = data.next_8_weeks_forecast.map(item => item.predicted_sales);

    renderChart(dates, sales);
}

function renderChart(labels, dataPoints) {
    const ctx = document.getElementById('forecastChart').getContext('2d');

    if (forecastChartInstance) {
        forecastChartInstance.destroy();
    }

    forecastChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Predicted Sales ($)',
                data: dataPoints,
                borderColor: '#8b5cf6',
                backgroundColor: 'rgba(139, 92, 246, 0.2)',
                borderWidth: 3,
                pointBackgroundColor: '#3b82f6',
                pointBorderColor: '#fff',
                pointBorderWidth: 2,
                pointRadius: 5,
                pointHoverRadius: 7,
                fill: true,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#f8fafc' } },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#fff',
                    bodyColor: '#fff',
                    borderColor: 'rgba(255,255,255,0.1)',
                    borderWidth: 1,
                    callbacks: {
                        label: function(context) {
                            let label = context.dataset.label || '';
                            if (label) label += ': ';
                            if (context.parsed.y !== null) {
                                label += new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(context.parsed.y);
                            }
                            return label;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8' }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { 
                        color: '#94a3b8',
                        callback: function(value) {
                            if (value >= 1000000) return '$' + (value / 1000000).toFixed(1) + 'M';
                            return '$' + value;
                        }
                    }
                }
            },
            interaction: {
                mode: 'nearest',
                axis: 'x',
                intersect: false
            }
        }
    });
}

function hideAll() {
    loadingState.classList.add('hidden');
    errorState.classList.add('hidden');
    resultsDashboard.classList.add('hidden');
}

function showError(msg) {
    hideAll();
    errorMsg.textContent = msg;
    errorState.classList.remove('hidden');
    errorState.classList.add('fade-in');
}
