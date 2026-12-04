const byId = (id) => document.getElementById(id);

const conversationId = crypto.randomUUID();

function showNumber(value) {
    return Number(value || 0).toLocaleString("en-IN");
}

function showAmount(value, currency) {
    const amount = Number(value || 0);
    return `${currency || ""} ${amount.toLocaleString("en-IN", {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2
    })}`.trim();
}

function showFeedback(message, type = "") {
    const element = byId("upload-feedback");
    element.textContent = message;
    element.className = `feedback ${type}`;
}

function addMessage(message, type) {
    const element = document.createElement("div");
    element.className = type === "user" ? "user-message" : "assistant-message";
    element.textContent = message;
    byId("chat-messages").appendChild(element);
    byId("chat-messages").scrollTop = byId("chat-messages").scrollHeight;
}

async function apiRequest(url, options = {}) {
    const response = await fetch(url, options);
    const contentType = response.headers.get("content-type") || "";
    const data = contentType.includes("application/json")
        ? await response.json()
        : await response.text();

    if (!response.ok) {
        const detail = typeof data === "object" && data !== null
            ? data.detail || JSON.stringify(data)
            : data;
        throw new Error(detail || `Request failed (${response.status})`);
    }

    return data;
}

async function loadHealth() {
    const dot = byId("sidebar-status-dot");
    const label = byId("sidebar-status-text");

    try {
        await apiRequest("/health");
        label.textContent = "API connected";
        dot.style.background = "#28b47f";
    } catch (error) {
        label.textContent = "API unavailable";
        dot.style.background = "#e05b5b";
    }
}

function renderSummary(groups) {
    const rows = Array.isArray(groups) ? groups : [];
    const invoiceCount = rows.reduce(
        (total, item) => total + Number(item.invoice_count || 0), 0
    );
    const invalidCount = rows.reduce(
        (total, item) => total + Number(item.invalid_count || 0), 0
    );
    const vendors = new Set(
        rows.map((item) => item.vendor_name).filter(Boolean)
    );

    byId("invoice-count").textContent = showNumber(invoiceCount);
    byId("invalid-count").textContent = showNumber(invalidCount);
    byId("vendor-count").textContent = showNumber(vendors.size);

    const currencies = new Map();
    rows.forEach((item) => {
        const currency = item.currency || "";
        currencies.set(
            currency,
            (currencies.get(currency) || 0) + Number(item.total_amount || 0)
        );
    });

    const values = [...currencies.entries()];
    byId("invoice-value").textContent = values.length
        ? values.map(([currency, amount]) => showAmount(amount, currency)).join(" / ")
        : "0";

    const body = byId("invoice-table-body");
    body.replaceChildren();

    if (!rows.length) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");
        cell.colSpan = 5;
        cell.className = "empty-state";
        cell.textContent = "No invoice records found yet. Upload an invoice to get started.";
        row.appendChild(cell);
        body.appendChild(row);
    } else {
        rows.forEach((item) => {
            const row = document.createElement("tr");
            [
                item.vendor_name || "Unknown vendor",
                item.currency || "—",
                showNumber(item.invoice_count),
                showNumber(item.invalid_count),
                showAmount(item.total_amount, item.currency)
            ].forEach((value) => {
                const cell = document.createElement("td");
                cell.textContent = value;
                row.appendChild(cell);
            });
            body.appendChild(row);
        });
    }

    renderVendors(rows);
}

function renderVendors(groups) {
    const container = byId("vendor-list");
    container.replaceChildren();

    const sorted = [...groups].sort(
        (a, b) => Number(b.total_amount || 0) - Number(a.total_amount || 0)
    );

    if (!sorted.length) {
        const empty = document.createElement("div");
        empty.className = "empty-state";
        empty.textContent = "Vendor insights will appear after invoices are processed.";
        container.appendChild(empty);
        return;
    }

    const maximum = Math.max(
        ...sorted.map((item) => Number(item.total_amount || 0)),
        1
    );

    sorted.slice(0, 6).forEach((item) => {
        const wrapper = document.createElement("div");
        wrapper.className = "vendor-row";

        const meta = document.createElement("div");
        meta.className = "vendor-meta";

        const name = document.createElement("span");
        name.className = "vendor-name";
        name.textContent = item.vendor_name || "Unknown vendor";

        const total = document.createElement("span");
        total.className = "vendor-total";
        total.textContent = showAmount(item.total_amount, item.currency);

        meta.append(name, total);

        const track = document.createElement("div");
        track.className = "bar-track";

        const fill = document.createElement("div");
        fill.className = "bar-fill";
        fill.style.width = `${Math.max(2, Number(item.total_amount || 0) / maximum * 100)}%`;

        track.appendChild(fill);
        wrapper.append(meta, track);
        container.appendChild(wrapper);
    });
}

async function loadDashboard() {
    const button = byId("refresh-button");
    button.disabled = true;
    button.textContent = "Refreshing...";

    try {
        const summary = await apiRequest("/invoices/summary");
        renderSummary(summary.groups || []);
    } catch (error) {
        byId("invoice-table-body").innerHTML =
            '<tr><td colspan="5" class="empty-state">Could not load invoice summary. Check the API connection.</td></tr>';
        byId("vendor-list").textContent = error.message;
    } finally {
        button.disabled = false;
        button.textContent = "Refresh data";
    }
}

byId("invoice-file").addEventListener("change", (event) => {
    const file = event.target.files[0];
    byId("selected-file").textContent = file
        ? `${file.name} (${(file.size / 1024).toFixed(1)} KB)`
        : "No file selected";
});

byId("upload-form").addEventListener("submit", async (event) => {
    event.preventDefault();

    const file = byId("invoice-file").files[0];
    if (!file) {
        showFeedback("Please choose an invoice file first.", "error");
        return;
    }

    const button = byId("upload-button");
    const resultBox = byId("upload-result");
    const formData = new FormData();
    formData.append("file", file);

    button.disabled = true;
    button.textContent = "Processing invoice...";
    resultBox.classList.add("hidden");
    showFeedback("Extracting and validating your invoice...");

    try {
        const result = await apiRequest("/invoices/extract", {
            method: "POST",
            body: formData
        });

        const invoice = result.invoice || {};
        const validation = result.validation || {};

        const details = [
            `Invoice: ${invoice.invoice_number || "Not available"}`,
            `Vendor: ${invoice.vendor_name || "Not available"}`,
            `Date: ${invoice.invoice_date || "Not available"}`,
            `Total: ${showAmount(invoice.total, invoice.currency)}`,
            `Record ID: ${result.record_id ?? "Not returned"}`,
            `Validation: ${validation.is_valid === false ? "Issues found" : "Completed"}`
        ];

        resultBox.textContent = details.join("\n");
        resultBox.classList.remove("hidden");
        showFeedback("Invoice processing completed.", "success");
        await loadDashboard();
    } catch (error) {
        showFeedback(`Upload failed: ${error.message}`, "error");
    } finally {
        button.disabled = false;
        button.textContent = "Extract and validate invoice";
    }
});

byId("chat-form").addEventListener("submit", async (event) => {
    event.preventDefault();

    const input = byId("chat-input");
    const button = byId("chat-button");
    const question = input.value.trim();

    if (!question) return;

    addMessage(question, "user");
    input.value = "";
    button.disabled = true;
    button.textContent = "Thinking...";

    try {
        const result = await apiRequest("/agent/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                question,
                conversation_id: conversationId
            })
        });

        addMessage(
            result.message || "The assistant returned no message.",
            "assistant"
        );
    } catch (error) {
        addMessage(`I couldn't complete that request: ${error.message}`, "assistant");
    } finally {
        button.disabled = false;
        button.textContent = "Send";
        input.focus();
    }
});

byId("refresh-button").addEventListener("click", async () => {
    await Promise.all([loadDashboard(), loadHealth()]);
});

document.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", () => {
        document.querySelectorAll(".nav-link").forEach((item) => {
            item.classList.remove("active");
        });
        link.classList.add("active");
    });
});

byId("today-label").textContent = new Date().toLocaleDateString("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric"
});

Promise.all([loadHealth(), loadDashboard()]);
