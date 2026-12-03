const API_URL = "https://explainable-credit-risk-engine.onrender.com";
const APPLICATION_HISTORY_KEY = "creditRiskDemoApplicationHistory";
const MINIMUM_CREDIT_SCORE = 600;
let evaluationVersion = 0;
let scoreUpdateTimer;
let selectedProvider = "";

const PROVIDER_LINKS = {
  TrueBalance: "https://www.truebalance.io/personal-loan",
  mPokket: "https://www.mpokket.in/personal-loan",
  slice: "https://slice.bank.in/",
  FinCrop: "https://loans.ramfincorp.com/?",
};

const FEATURE_NAMES = {
  dti_ratio: "Debt-to-Income Ratio",
  loan_to_income_ratio: "Loan-to-Income Ratio",
  emi_burden_ratio: "EMI Burden Ratio",
  credit_utilization_pct: "Credit Utilization %",
  num_late_payments_12m: "Late Payments (12m)",
  credit_score: "Credit Bureau Score",
  cashflow_volatility_index: "Cash-Flow Volatility",
  employment_years: "Employment Stability",
  upi_transaction_velocity: "UPI Transaction Velocity",
  utility_payment_consistency: "Utility Payment Consistency",
  behavioral_risk_flag: "Behavioral Risk Flag",
  digital_risk_flag: "Digital Risk Flag",
  age: "Applicant Age",
};

const ADVERSE_TEXT = {
  dti_ratio: "Total monthly debt obligations exceed optimal affordability thresholds.",
  loan_to_income_ratio: "Requested loan is large relative to monthly income.",
  credit_utilization_pct: "High revolving credit utilization indicates liquidity stress.",
  num_late_payments_12m: "Recent delinquency history raises default risk.",
  credit_score: "CIBIL-style bureau score is below the automated prime benchmark.",
  cashflow_volatility_index: "Irregular 90-day cash-flow patterns were detected.",
  employment_years: "Short employment tenure reduces income stability.",
  utility_payment_consistency: "Utility-payment consistency is below an acceptable range.",
  behavioral_risk_flag: "One or more behavioral risk indicators are active.",
};

function payloadFromForm() {
  return {
    age: Number(document.getElementById("age").value),
    gender: document.getElementById("gender").value,
    monthly_income_inr: Number(document.getElementById("monthly_income_inr").value),
    loan_amount_inr: Number(document.getElementById("loan_amount_inr").value),
    loan_tenure_months: Number(document.getElementById("loan_tenure_months").value),
    credit_score: Number(document.getElementById("credit_score").value),
    existing_emi_inr: Number(document.getElementById("existing_emi_inr").value),
    credit_utilization_pct: Number(document.getElementById("credit_utilization_pct").value),
    num_late_payments_12m: Number(document.getElementById("num_late_payments_12m").value),
    employment_years: Number(document.getElementById("employment_years").value),
    cashflow_volatility_index: Number(document.getElementById("cashflow_volatility_index").value),
    upi_transaction_velocity: Number(document.getElementById("upi_transaction_velocity").value),
    utility_payment_consistency: Number(document.getElementById("utility_payment_consistency").value),
  };
}

function improvementRecommendations(payload, pdPct, dti) {
  const scorePolicyDecline = payload.credit_score < MINIMUM_CREDIT_SCORE;
  if (pdPct < 30 && !scorePolicyDecline) return ["No improvement action is suggested by this estimate."];

  const recommendations = [];
  if (dti >= 0.40) {
    recommendations.push(
      `Estimated existing and new EMIs use about ${(dti * 100).toFixed(0)}% of monthly income. ` +
      "Consider paying down existing debt, requesting a smaller amount, or comparing a longer tenure " +
      "while checking the total interest cost. Lenders set their own affordability limits."
    );
  }
  if (scorePolicyDecline) {
    recommendations.push(
      `Your credit score (${payload.credit_score}) is below this demo's minimum of ${MINIMUM_CREDIT_SCORE}. ` +
      "Review your CIBIL report for errors, keep repayments on time, and check again after updated records appear."
    );
  }
  if (payload.credit_utilization_pct >= 30) {
    recommendations.push(
      `Gradually lower revolving-credit utilization (currently ${payload.credit_utilization_pct.toFixed(1)}%); ` +
      "aiming below 30% may help if affordable, but do not take on extra debt to reach a target."
    );
  }
  if (payload.num_late_payments_12m > 0) {
    recommendations.push(
      "Bring overdue accounts current and build a consistent on-time repayment history. " +
      "It can take time for updated payments to appear on your credit report."
    );
  }
  if (!scorePolicyDecline && payload.credit_score < 700) {
    recommendations.push(
      "Review your CIBIL/credit reports for errors and dispute inaccuracies with the bureau; " +
      "keep all repayments on time and avoid frequent new credit applications."
    );
  }
  if (payload.employment_years < 2) {
    recommendations.push(
      "Build a stable, documented income history; keep payslips and bank statements, " +
      "or tax returns if self-employed."
    );
  }
  if (payload.cashflow_volatility_index >= 0.55) {
    recommendations.push(
      "Track monthly cash flow, avoid bounced payments or overdrafts, and build a buffer " +
      "for regular expenses where possible."
    );
  }
  if (payload.utility_payment_consistency < 0.80) {
    recommendations.push(
      "Pay utility bills by their due dates and keep payment records to build a consistent history."
    );
  }
  if (!recommendations.length) {
    recommendations.push(
      "Review your credit report and current debts, and ask a lender which criteria affected " +
      "its decision before applying again."
    );
  }
  return recommendations;
}

function loadPreset(type) {
  const low = type === "low";
  document.getElementById("age").value = low ? 34 : 25;
  document.getElementById("gender").value = low ? "Female" : "Male";
  document.getElementById("monthly_income_inr").value = low ? 110000 : 42000;
  document.getElementById("loan_amount_inr").value = low ? 450000 : 650000;
  document.getElementById("loan_tenure_months").value = 36;
  document.getElementById("credit_score").value = low ? 785 : 610;
  document.getElementById("existing_emi_inr").value = low ? 10000 : 15000;
  document.getElementById("credit_utilization_pct").value = low ? 18 : 84;
  document.getElementById("utilVal").innerText = (low ? 18 : 84) + "%";
  document.getElementById("num_late_payments_12m").value = low ? 0 : 3;
  document.getElementById("employment_years").value = low ? 7 : 0.8;
  document.getElementById("cashflow_volatility_index").value = low ? 0.16 : 0.72;
  document.getElementById("volVal").innerText = low ? "0.16" : "0.72";
  document.getElementById("upi_transaction_velocity").value = low ? 22 : 68;
  document.getElementById("utility_payment_consistency").value = low ? 0.92 : 0.58;
  evaluateApplication();
}

async function evaluateApplication(e) {
  if (e) e.preventDefault();
  const currentEvaluation = ++evaluationVersion;
  const started = performance.now();
  const payload = payloadFromForm();
  let result;
  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) throw new Error(`API returned ${response.status}`);
    result = await response.json();
  } catch (error) {
    const r = 0.12 / 12;
    const n = payload.loan_tenure_months;
    const emi = payload.loan_amount_inr * r * Math.pow(1 + r, n) /
      (Math.pow(1 + r, n) - 1);
    const dti = (payload.existing_emi_inr + emi) / Math.max(payload.monthly_income_inr, 1);
    const logOdds = -2.2 + 3.2 * (dti - 0.40) +
      0.035 * (payload.credit_utilization_pct - 40) +
      0.65 * payload.num_late_payments_12m -
      0.012 * (payload.credit_score - 700) +
      1.4 * (payload.cashflow_volatility_index - 0.35) -
      0.06 * payload.employment_years -
      1.4 * (payload.utility_payment_consistency - 0.70);
    const probability = 1 / (1 + Math.exp(-logOdds));
    const pdPct = probability * 100;
    const recommendations = improvementRecommendations(payload, pdPct, dti);
    const policyReasons = payload.credit_score < MINIMUM_CREDIT_SCORE
      ? [`Credit score ${payload.credit_score} is below this demo's minimum of ${MINIMUM_CREDIT_SCORE}; the application is declined by the score policy.`]
      : [];
    result = {
      probability_of_default_pct: Number(pdPct.toFixed(2)),
      dti_ratio: Number(dti.toFixed(3)),
      loan_to_income_ratio: Number((payload.loan_amount_inr / payload.monthly_income_inr).toFixed(3)),
      emi_burden_ratio: Number(dti.toFixed(3)),
      decision: policyReasons.length ? "DECLINED" : pdPct < 30 ? "APPROVED" : pdPct < 55 ? "MANUAL REVIEW" : "DECLINED",
      policy_reasons: policyReasons,
      impacts: {
        dti_ratio: Number(((dti - 0.38) * 48).toFixed(2)),
        credit_utilization_pct: Number(((payload.credit_utilization_pct - 35) * 0.32).toFixed(2)),
        num_late_payments_12m: Number((payload.num_late_payments_12m * 7.8).toFixed(2)),
        credit_score: Number(((720 - payload.credit_score) * 0.13).toFixed(2)),
        cashflow_volatility_index: Number(((payload.cashflow_volatility_index - 0.30) * 18).toFixed(2)),
        employment_years: Number(((4.0 - payload.employment_years) * 0.75).toFixed(2)),
        utility_payment_consistency: Number(((0.75 - payload.utility_payment_consistency) * 12).toFixed(2)),
      },
      counterfactuals: { recommendations },
      model_version: "offline-fallback",
    };
    if (result.decision === "APPROVED") {
      const monthlyRate = 0.12 / 12;
      const totalMonths = payload.loan_tenure_months;
      const monthlyEmi = payload.loan_amount_inr * monthlyRate *
        Math.pow(1 + monthlyRate, totalMonths) /
        (Math.pow(1 + monthlyRate, totalMonths) - 1);
      result.loan_offer = {
        loan_amount_inr: payload.loan_amount_inr,
        tenure_months: totalMonths,
        annual_interest_rate_assumption_pct: 12,
        estimated_monthly_emi_inr: monthlyEmi,
        estimated_total_repayment_inr: monthlyEmi * totalMonths,
        is_illustrative: true,
      };
    }
  }
  if (currentEvaluation !== evaluationVersion) return;
  renderUI(result, Math.max(4, Math.round(performance.now() - started)));
}

function renderUI(data, latency) {
  const banner = document.getElementById("decisionBanner");
  banner.className = "decision-banner";
  if (data.decision === "MANUAL REVIEW") banner.classList.add("review");
  if (data.decision === "DECLINED") banner.classList.add("declined");
  document.getElementById("decisionText").innerText = data.decision;
  document.getElementById("pdText").innerText = data.probability_of_default_pct + "%";
  const policyReasons = data.policy_reasons || [];
  const policyMessage = document.getElementById("policyMessage");
  policyMessage.className = "policy-message";
  policyMessage.hidden = policyReasons.length === 0;
  document.getElementById("counterfactualAccordion").open = data.decision !== "APPROVED";
  policyMessage.textContent = policyReasons.length
    ? `${policyReasons.join(" ")} The model probability does not override this demo policy.`
    : "";
  document.getElementById("dtiText").innerText = (data.dti_ratio * 100).toFixed(1) + "%";
  document.getElementById("latencyText").innerText = latency + " ms";
  const pd = data.probability_of_default_pct;
  document.getElementById("gradeText").innerText =
    policyReasons.length ? "Policy Decline (score below 600)" :
      pd < 15 ? "Grade A (Prime)" : pd < 30 ? "Grade B (Standard)" : pd < 55 ? "Grade C (Subprime)" : "Grade D (High Risk)";

  const chart = document.getElementById("shapChart");
  chart.innerHTML = "";
  const entries = Object.entries(data.impacts || {}).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const maxAbs = Math.max(...entries.map(([, value]) => Math.abs(value)), 10);
  entries.forEach(([key, value]) => {
    const positive = value > 0;
    const row = document.createElement("div");
    row.className = "shap-row";
    row.innerHTML = `
      <span>${FEATURE_NAMES[key] || key}</span>
      <div class="bar-track"><div class="bar-fill ${positive ? "bar-pos" : "bar-neg"}"
           style="width:${Math.min(100, Math.round(Math.abs(value) / maxAbs * 100))}%"></div></div>
      <span class="impact-num" style="color:${positive ? "#dc2626" : "#16a34a"}">${positive ? "+" : ""}${value}%</span>`;
    chart.appendChild(row);
  });

  const reasons = document.getElementById("reasonList");
  reasons.innerHTML = "";
  const riskDrivers = entries.filter(([, value]) => value > 1.5).slice(0, 3);
  policyReasons.forEach((reason) => {
    const li = document.createElement("li");
    li.textContent = reason;
    reasons.appendChild(li);
  });
  if (!riskDrivers.length && !policyReasons.length) reasons.innerHTML = "<li>No major risk driver exceeds the adverse-action threshold.</li>";
  else riskDrivers.forEach(([key, value]) => {
    const li = document.createElement("li");
    li.innerHTML = `<strong>+${value}% risk impact:</strong> ${ADVERSE_TEXT[key] || key}`;
    reasons.appendChild(li);
  });

  const counterfactuals = document.getElementById("counterfactualList");
  counterfactuals.innerHTML = "";
  (data.counterfactuals?.recommendations || ["No recommendation available."]).forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    counterfactuals.appendChild(li);
  });

  renderRiskChart(data);
  renderLoanOffer(data);
  window.currentLoanDecision = data;
}

function formatInr(amount) {
  return `₹${Number(amount).toLocaleString("en-IN", {
    maximumFractionDigits: 0,
  })}`;
}

function renderLoanOffer(data) {
  const offer = data.loan_offer;
  const offerSection = document.getElementById("loanOffer");
  const isApproved = data.decision === "APPROVED" && Boolean(offer);
  offerSection.hidden = !isApproved;
  if (!isApproved) return;

  document.getElementById("offerAmount").textContent = formatInr(offer.loan_amount_inr);
  document.getElementById("offerEmi").textContent = `${formatInr(offer.estimated_monthly_emi_inr)} / month`;
  document.getElementById("offerTenure").textContent = `${offer.tenure_months} months`;
  document.getElementById("offerRate").textContent = `${offer.annual_interest_rate_assumption_pct}% p.a. (assumed)`;
  document.getElementById("offerTotal").textContent = formatInr(offer.estimated_total_repayment_inr);
}

function getApplicationHistory() {
  const saved = localStorage.getItem(APPLICATION_HISTORY_KEY);
  if (!saved) return [];
  const history = JSON.parse(saved);
  if (!Array.isArray(history)) throw new Error("Saved application history has an invalid format.");
  return history;
}

function saveApplicationRecord(record) {
  const history = getApplicationHistory();
  history.unshift(record);
  localStorage.setItem(APPLICATION_HISTORY_KEY, JSON.stringify(history.slice(0, 100)));
  renderApplicationHistory();
}

function renderApplicationHistory() {
  const container = document.getElementById("applicationHistory");
  container.replaceChildren();
  let history;
  try {
    history = getApplicationHistory();
  } catch (error) {
    const message = document.createElement("p");
    message.className = "history-empty";
    message.textContent = `Could not read application history: ${error.message}`;
    container.appendChild(message);
    return;
  }
  if (!history.length) {
    const message = document.createElement("p");
    message.className = "history-empty";
    message.textContent = "No saved demo applications in this browser.";
    container.appendChild(message);
    return;
  }

  const wrapper = document.createElement("div");
  wrapper.className = "history-table-wrap";
  const table = document.createElement("table");
  table.className = "history-table";
  const headings = ["Provider", "Reference", "Submitted", "Requested amount", "Term", "Estimated EMI", "Risk result", "Status"];
  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  headings.forEach((heading) => {
    const th = document.createElement("th");
    th.textContent = heading;
    headerRow.appendChild(th);
  });
  thead.appendChild(headerRow);
  const tbody = document.createElement("tbody");
  history.forEach((record) => {
    const row = document.createElement("tr");
    const values = [
      record.provider || "—",
      record.reference,
      new Date(record.submittedAt).toLocaleString(),
      formatInr(record.loanAmountInr),
      `${record.tenureMonths} months`,
      record.monthlyEmiInr ? `${formatInr(record.monthlyEmiInr)} / month` : "—",
      `${record.probabilityOfDefaultPct}% PD`,
      record.status,
    ];
    values.forEach((value) => {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.appendChild(cell);
    });
    tbody.appendChild(row);
  });
  table.append(thead, tbody);
  wrapper.appendChild(table);
  container.appendChild(wrapper);
}

function startDemoApplication(provider) {
  if (!Object.prototype.hasOwnProperty.call(PROVIDER_LINKS, provider)) return;
  selectedProvider = provider;
  document.getElementById("selectedProviderName").textContent = provider;
  document.getElementById("providerApplicationForm").reset();
  document.getElementById("providerApplicationStatus").textContent = "";
  document.getElementById("providerNextStep").hidden = true;
  const applicationSection = document.getElementById("providerApplicationSection");
  applicationSection.hidden = false;
  applicationSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function submitProviderApplication(event) {
  event.preventDefault();
  const status = document.getElementById("providerApplicationStatus");
  if (!selectedProvider || !PROVIDER_LINKS[selectedProvider]) {
    status.textContent = "Choose a provider before starting the demo application.";
    return;
  }
  if (!loanForm.checkValidity()) {
    loanForm.reportValidity();
    status.textContent = "Complete the financial profile before running the demo check.";
    return;
  }

  const submitButton = document.querySelector("#providerApplicationForm button[type='submit']");
  submitButton.disabled = true;
  status.textContent = "Checking the financial profile with this project's model and policy…";
  const started = performance.now();
  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payloadFromForm()),
    });
    if (!response.ok) throw new Error(`Risk API returned ${response.status}`);
    const result = await response.json();
    renderUI(result, Math.max(4, Math.round(performance.now() - started)));

    const reference = `DEMO-${Date.now().toString(36).toUpperCase()}-${Math.random().toString(36).slice(2, 7).toUpperCase()}`;
    const statusLabel = result.decision === "APPROVED"
      ? "Simulated eligible"
      : result.decision === "MANUAL REVIEW"
        ? "Simulated manual review"
        : "Simulated decline";
    let message = result.decision === "APPROVED"
      ? `Simulation result: this profile passed the project's screen. This is not ${selectedProvider}'s approval.`
      : result.decision === "MANUAL REVIEW"
        ? `Simulation result: manual review is suggested. Check the risk factors and recommendations before contacting ${selectedProvider}.`
        : `Simulation result: this profile did not pass the project's screen. Review the reasons and improvement suggestions before checking ${selectedProvider}'s actual criteria.`;

    try {
      saveApplicationRecord({
        provider: selectedProvider,
        reference,
        submittedAt: new Date().toISOString(),
        loanAmountInr: Number(document.getElementById("loan_amount_inr").value),
        tenureMonths: Number(document.getElementById("loan_tenure_months").value),
        monthlyEmiInr: result.loan_offer?.estimated_monthly_emi_inr || 0,
        probabilityOfDefaultPct: result.probability_of_default_pct,
        status: statusLabel,
      });
    } catch (error) {
      message += ` The assessment completed, but its browser-only history could not be saved: ${error.message}`;
    }

    message += ` Demo reference: ${reference}. No lender was contacted.`;
    status.textContent = message;
    const nextStep = document.getElementById("providerNextStep");
    nextStep.href = PROVIDER_LINKS[selectedProvider];
    nextStep.textContent = `Open ${selectedProvider}'s official site to check its actual eligibility`;
    nextStep.hidden = false;
    document.getElementById("providerApplicationForm").reset();
  } catch (error) {
    status.textContent = `Could not complete the demo check: ${error.message}`;
  } finally {
    submitButton.disabled = false;
  }
}

let riskChart;
function renderRiskChart(data) {
  if (typeof Chart === "undefined") return;
  const ctx = document.getElementById("riskChart");
  const pd = data.probability_of_default_pct;
  if (riskChart) riskChart.destroy();
  riskChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Default risk", "Expected non-default"],
      datasets: [{ data: [pd, 100 - pd], backgroundColor: ["#dc2626", "#16a34a"], borderWidth: 0 }],
    },
    options: {
      responsive: true,
      plugins: { legend: { position: "bottom" }, title: { display: true, text: "Probability of Default" } },
    },
  });
}

function downloadPdfReport() {
  if (!window.currentLoanDecision || typeof jspdf === "undefined") return;
  const { jsPDF } = jspdf;
  const data = window.currentLoanDecision;
  const payload = payloadFromForm();
  const doc = new jsPDF();
  doc.setFontSize(16);
  doc.text("Loan Decision Report", 14, 18);
  doc.setFontSize(10);
  doc.text(`Decision: ${data.decision}`, 14, 32);
  doc.text(`Probability of default: ${data.probability_of_default_pct}%`, 14, 39);
  doc.text(`DTI ratio: ${(data.dti_ratio * 100).toFixed(1)}%`, 14, 46);
  doc.text(`Loan amount: INR ${payload.loan_amount_inr.toLocaleString("en-IN")}`, 14, 53);
  doc.text(`Credit score: ${payload.credit_score}`, 14, 60);
  doc.text(`Model version: ${data.model_version || "unknown"}`, 14, 67);
  let y = 79;
  (data.policy_reasons || []).forEach((reason) => {
    const lines = doc.splitTextToSize(reason, 180);
    doc.text(lines, 14, y);
    y += lines.length * 6 + 2;
  });
  if (data.loan_offer) {
    doc.text(`Indicative EMI: INR ${Math.round(data.loan_offer.estimated_monthly_emi_inr).toLocaleString("en-IN")}`, 14, y);
    y += 7;
    doc.text(`Estimated total repayment: INR ${Math.round(data.loan_offer.estimated_total_repayment_inr).toLocaleString("en-IN")}`, 14, y);
    y += 7;
    doc.text("Illustrative only; not a lender's offer or loan approval.", 14, y);
    y += 10;
  }
  doc.text("Counterfactual recommendations:", 14, y);
  y += 8;
  (data.counterfactuals?.recommendations || []).forEach((text) => {
    const lines = doc.splitTextToSize(text, 180);
    doc.text(lines, 14, y);
    y += lines.length * 6 + 2;
  });
  doc.save("loan_decision_report.pdf");
}

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((header) => header.trim());
  return lines.slice(1).map((line) => {
    const values = line.split(",").map((value) => value.trim());
    return Object.fromEntries(headers.map((header, index) => [header, values[index] ?? ""]));
  });
}

async function batchPredict(file) {
  const status = document.getElementById("batchStatus");
  const results = document.getElementById("batchResults");
  try {
    const rows = parseCsv(await file.text());
    if (!rows.length) throw new Error("CSV contains no applicant rows.");
    const applications = rows.map((row) => ({
      age: Number(row.age),
      gender: row.gender || "Prefer not to say",
      monthly_income_inr: Number(row.monthly_income_inr),
      loan_amount_inr: Number(row.loan_amount_inr),
      loan_tenure_months: Number(row.loan_tenure_months),
      credit_score: Number(row.credit_score),
      existing_emi_inr: Number(row.existing_emi_inr),
      credit_utilization_pct: Number(row.credit_utilization_pct),
      num_late_payments_12m: Number(row.num_late_payments_12m),
      employment_years: Number(row.employment_years),
      cashflow_volatility_index: Number(row.cashflow_volatility_index),
      upi_transaction_velocity: Number(row.upi_transaction_velocity || 0),
      utility_payment_consistency: Number(row.utility_payment_consistency || 0.8),
    }));
    const response = await fetch(`${API_URL}/predict/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ applications }),
    });
    if (!response.ok) throw new Error(`Batch API returned ${response.status}`);
    const output = await response.json();
    status.textContent = `Processed ${output.count} applicants successfully.`;
    results.innerHTML = `<table class="batch-table"><thead><tr><th>Applicant</th><th>PD</th><th>Decision</th><th>Policy reason</th></tr></thead><tbody>` +
      output.results.map((item, index) => `<tr><td>${index + 1}</td><td>${item.probability_of_default_pct}%</td><td>${item.decision}</td><td>${(item.policy_reasons || []).join("; ")}</td></tr>`).join("") +
      "</tbody></table>";
  } catch (error) {
    status.textContent = `Batch processing failed: ${error.message}`;
  }
}

const loanForm = document.getElementById("loanForm");
loanForm.addEventListener("submit", (event) => {
  clearTimeout(scoreUpdateTimer);
  evaluateApplication(event);
});
document.getElementById("credit_score").addEventListener("input", (event) => {
  clearTimeout(scoreUpdateTimer);
  evaluationVersion += 1;

  const score = event.currentTarget.valueAsNumber;
  const isBelowMinimum = Number.isFinite(score) && score < MINIMUM_CREDIT_SCORE;
  const banner = document.getElementById("decisionBanner");
  banner.className = isBelowMinimum ? "decision-banner declined" : "decision-banner review";
  document.getElementById("decisionText").textContent = isBelowMinimum ? "DECLINED" : "RE-EVALUATE";
  document.getElementById("pdText").textContent = "—";
  document.getElementById("dtiText").textContent = "—";
  document.getElementById("gradeText").textContent = isBelowMinimum
    ? `Policy Decline (score below ${MINIMUM_CREDIT_SCORE})`
    : "Awaiting updated score";
  document.getElementById("latencyText").textContent = "—";
  document.getElementById("loanOffer").hidden = true;

  const policyMessage = document.getElementById("policyMessage");
  policyMessage.hidden = false;
  document.getElementById("counterfactualAccordion").open = isBelowMinimum;
  policyMessage.className = isBelowMinimum ? "policy-message" : "policy-message pending";
  policyMessage.textContent = isBelowMinimum
    ? `Credit score ${score} is below this demo's minimum of ${MINIMUM_CREDIT_SCORE}; the application is declined. Refreshing the risk explanation…`
    : "Credit score changed; refreshing the assessment…";

  document.getElementById("shapChart").replaceChildren();
  document.getElementById("reasonList").replaceChildren();
  const recommendationList = document.getElementById("counterfactualList");
  recommendationList.replaceChildren();
  const pendingItem = document.createElement("li");
  pendingItem.textContent = "Refreshing recommendations for the updated score…";
  recommendationList.appendChild(pendingItem);
  if (riskChart) {
    riskChart.destroy();
    riskChart = undefined;
  }

  scoreUpdateTimer = setTimeout(() => {
    if (loanForm.checkValidity()) evaluateApplication();
  }, 500);
});
document.getElementById("downloadPdf").addEventListener("click", downloadPdfReport);
document.querySelectorAll(".provider-demo-start").forEach((button) => {
  button.addEventListener("click", () => startDemoApplication(button.dataset.provider));
});
document.getElementById("closeProviderApplication").addEventListener("click", () => {
  document.getElementById("providerApplicationSection").hidden = true;
  document.getElementById("providerApplicationForm").reset();
});
document.getElementById("providerApplicationForm").addEventListener("submit", submitProviderApplication);
const chartAccordion = document.getElementById("chartAccordion");
chartAccordion.addEventListener("toggle", () => {
  if (chartAccordion.open && riskChart) riskChart.resize();
});
document.getElementById("clearApplicationHistory").addEventListener("click", () => {
  localStorage.removeItem(APPLICATION_HISTORY_KEY);
  renderApplicationHistory();
});
document.getElementById("batchToggle").addEventListener("click", () => {
  document.getElementById("batchSection").hidden = !document.getElementById("batchSection").hidden;
});
document.getElementById("batchFile").addEventListener("change", (event) => {
  if (event.target.files[0]) batchPredict(event.target.files[0]);
});
window.addEventListener("DOMContentLoaded", () => {
  renderApplicationHistory();
  evaluateApplication();
});
