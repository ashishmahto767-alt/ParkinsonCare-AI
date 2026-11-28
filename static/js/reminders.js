const timeInput = document.querySelector("#reminder-time");
const saveButton = document.querySelector("#save-reminder");
const statusOutput = document.querySelector("#reminder-status");
const reminderKey = "parkinsoncare-demo-checkin-time";

if (timeInput && saveButton && statusOutput) {
    timeInput.value = window.localStorage.getItem(reminderKey) || "";

    saveButton.addEventListener("click", async () => {
        if (!timeInput.value) {
            statusOutput.textContent = "Choose a time first.";
            return;
        }
        window.localStorage.setItem(reminderKey, timeInput.value);
        if ("Notification" in window && Notification.permission === "default") {
            try {
                await Notification.requestPermission();
            } catch (_error) {
                statusOutput.textContent = "Saved in this browser, but notification permission could not be requested.";
                return;
            }
        }
        statusOutput.textContent = "Notification" in window && Notification.permission === "granted"
            ? "Saved. Keep this dashboard open to receive the browser reminder."
            : "Saved in this browser. Notifications are unavailable or blocked; keep this dashboard open to see the in-page prompt.";
    });

    let notifiedForMinute = "";
    window.setInterval(() => {
        const now = new Date();
        const hhmm = `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
        const minuteKey = `${now.toDateString()}-${hhmm}`;
        if (timeInput.value && hhmm === timeInput.value && minuteKey !== notifiedForMinute) {
            notifiedForMinute = minuteKey;
            statusOutput.textContent = "Your optional symptom check-in reminder is due.";
            if ("Notification" in window && Notification.permission === "granted") {
                new Notification("ParkinsonCare AI", { body: "Your optional symptom check-in reminder is due." });
            }
        }
    }, 30000);
}
