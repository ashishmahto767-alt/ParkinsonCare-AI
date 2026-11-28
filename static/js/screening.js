(() => {
    const dataElement = document.getElementById("screening-sample-data");
    const form = document.querySelector(".feature-form");
    const status = document.getElementById("sample-fill-status");

    if (!dataElement || !(form instanceof HTMLFormElement) || !status) {
        return;
    }

    const samples = JSON.parse(dataElement.textContent || "{}");
    const inputs = Array.from(
        form.querySelectorAll('input[type="number"]'),
    );

    document.querySelectorAll("[data-sample-fill]").forEach((button) => {
        button.addEventListener("click", () => {
            const sampleName = button.dataset.sampleFill;
            const values = samples[sampleName];

            if (!Array.isArray(values) || values.length !== inputs.length) {
                status.textContent = "Sample values are unavailable.";
                return;
            }

            inputs.forEach((input, index) => {
                input.value = String(values[index]);
            });
            status.textContent = "Sample dataset values loaded into the manual form.";
        });
    });
})();
