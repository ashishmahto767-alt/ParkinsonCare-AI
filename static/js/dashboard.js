(() => {
    const dataElement = document.getElementById("symptom-trend-data");
    const canvas = document.getElementById("symptom-trend-chart");
    const fallback = document.getElementById("symptom-chart-fallback");

    if (!dataElement || !(canvas instanceof HTMLCanvasElement) || !fallback) {
        return;
    }

    if (typeof Chart === "undefined") {
        fallback.hidden = false;
        return;
    }

    const rows = JSON.parse(dataElement.textContent || "[]");
    const context = canvas.getContext("2d");
    if (!context) {
        fallback.hidden = false;
        return;
    }

    new Chart(context, {
        type: "line",
        data: {
            labels: rows.map((row) => row.entry_date),
            datasets: [
                {
                    label: "Tremor",
                    data: rows.map((row) => row.tremor),
                    borderColor: "#c56c64",
                    backgroundColor: "#c56c64",
                    tension: 0.3,
                    pointRadius: 3,
                },
                {
                    label: "Speech",
                    data: rows.map((row) => row.speech),
                    borderColor: "#527ca6",
                    backgroundColor: "#527ca6",
                    tension: 0.3,
                    pointRadius: 3,
                },
                {
                    label: "Movement",
                    data: rows.map((row) => row.movement),
                    borderColor: "#479878",
                    backgroundColor: "#479878",
                    tension: 0.3,
                    pointRadius: 3,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                intersect: false,
                mode: "index",
            },
            plugins: {
                legend: {
                    position: "bottom",
                },
            },
            scales: {
                y: {
                    min: 0,
                    max: 5,
                    ticks: {
                        stepSize: 1,
                    },
                },
                x: {
                    grid: {
                        display: false,
                    },
                },
            },
        },
    });
})();
