(() => {
    const body = document.body;
    const themeSelect = document.getElementById("theme-choice");
    const fontSelect = document.getElementById("font-choice");
    const status = document.getElementById("appearance-status");
    const themes = ["light", "dark", "high-contrast"];
    const fonts = ["system", "serif", "monospace"];

    function showStorageWarning() {
        if (status) {
            status.textContent = "Preference applies on this page, but browser storage is unavailable.";
        }
    }

    function readPreference(key, choices, fallback) {
        try {
            const saved = window.localStorage.getItem(key);
            return choices.includes(saved) ? saved : fallback;
        } catch {
            showStorageWarning();
            return fallback;
        }
    }

    function savePreference(key, value) {
        try {
            window.localStorage.setItem(key, value);
            if (status) {
                status.textContent = "";
            }
        } catch {
            showStorageWarning();
        }
    }

    function applyChoice(prefix, choices, value) {
        choices.forEach((choice) => body.classList.remove(`${prefix}-${choice}`));
        body.classList.add(`${prefix}-${value}`);
    }

    const theme = readPreference("parkinsoncare-theme", themes, "light");
    const font = readPreference("parkinsoncare-font", fonts, "system");
    applyChoice("theme", themes, theme);
    applyChoice("font", fonts, font);

    if (themeSelect) {
        themeSelect.value = theme;
        themeSelect.addEventListener("change", () => {
            if (!themes.includes(themeSelect.value)) {
                return;
            }
            applyChoice("theme", themes, themeSelect.value);
            savePreference("parkinsoncare-theme", themeSelect.value);
        });
    }

    if (fontSelect) {
        fontSelect.value = font;
        fontSelect.addEventListener("change", () => {
            if (!fonts.includes(fontSelect.value)) {
                return;
            }
            applyChoice("font", fonts, fontSelect.value);
            savePreference("parkinsoncare-font", fontSelect.value);
        });
    }
})();
