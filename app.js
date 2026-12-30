const ARS = (v) => `$${Math.round(v).toLocaleString("es-AR")}`;

const DATA = {
  counts2025: { Mujer: 723, Hombre: 3329, Otros: 35 },
  medians2025: { Mujer: 2800000, Hombre: 3300000 },
  comp: {
    "2020": { Mujer: 101246, Hombre: 121028 },
    "2025": { Mujer: 3105291, Hombre: 3643841 }
  },
  seniorityMedians: {
    labels: ["Junior", "Semi-Senior", "Senior"],
    Mujer: [1850000, 2750000, 3850000],
    Hombre: [2100000, 3150000, 4300000]
  },
  studiesMedians: {
    labels: ["Terciario", "Universitario", "Posgrado/Esp.", "Maestría"],
    Mujer: [3400000, 3900000, 4450000, 4800000],
    Hombre: [3950000, 4350000, 4950000, 5400000]
  },
  regression: {
    years: [0, 5, 10, 15, 20, 25, 30],
    Mujer: [2200000, 2750000, 3300000, 3850000, 4400000, 4950000, 5500000],
    Hombre: [2550000, 3180000, 3810000, 4440000, 5070000, 5700000, 6330000]
  }
};

window.addEventListener("DOMContentLoaded", () => {
  // 1. Distribución comparativa (curvas estilo KDE 2025)
  new Chart(document.getElementById("distChart"), {
    type: "line",
    data: {
      labels: ["$0.5M", "$1.5M", "$2.5M", "$3.5M", "$4.5M", "$5.5M", "$6.5M", "$7.5M"],
      datasets: [
        {
          label: "Mujer (2025)",
          data: [0.08, 0.24, 0.34, 0.25, 0.14, 0.07, 0.03, 0.01],
          borderColor: "#c9186b",
          backgroundColor: "rgba(201, 24, 107, 0.22)",
          fill: true,
          tension: 0.35
        },
        {
          label: "Hombre (2025)",
          data: [0.05, 0.17, 0.29, 0.33, 0.22, 0.12, 0.06, 0.03],
          borderColor: "#8b5cf6",
          backgroundColor: "rgba(139, 92, 246, 0.16)",
          fill: true,
          tension: 0.35
        }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  // 2. Mediana 2025
  new Chart(document.getElementById("compSampleChart"), {
    type: "bar",
    data: {
      labels: ["Mujer", "Hombre"],
      datasets: [{
        label: "Mediana Salarial Bruta (ARS)",
        data: [DATA.medians2025.Mujer, DATA.medians2025.Hombre],
        backgroundColor: ["#ff6b8b", "#a78bfa"],
        borderColor: ["#c9186b", "#6d28d9"],
        borderWidth: 1.5
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { tooltip: { callbacks: { label: (c) => ARS(c.raw) } } }
    }
  });

  // 3. Evolución 2020 vs 2025
  new Chart(document.getElementById("evoChart"), {
    type: "line",
    data: {
      labels: ["2020", "2025"],
      datasets: [
        {
          label: "Mujer (Media ARS)",
          data: [DATA.comp["2020"].Mujer, DATA.comp["2025"].Mujer],
          borderColor: "#c9186b",
          backgroundColor: "#c9186b",
          pointRadius: 6
        },
        {
          label: "Hombre (Media ARS)",
          data: [DATA.comp["2020"].Hombre, DATA.comp["2025"].Hombre],
          borderColor: "#8b5cf6",
          backgroundColor: "#8b5cf6",
          pointRadius: 6
        }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  // 4. Seniority
  new Chart(document.getElementById("seniorityChart"), {
    type: "bar",
    data: {
      labels: DATA.seniorityMedians.labels,
      datasets: [
        { label: "Mujer", data: DATA.seniorityMedians.Mujer, backgroundColor: "#f472b6" },
        { label: "Hombre", data: DATA.seniorityMedians.Hombre, backgroundColor: "#c4b5fd" }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  // 5. Estudios (Senior)
  new Chart(document.getElementById("studiesChart"), {
    type: "bar",
    data: {
      labels: DATA.studiesMedians.labels,
      datasets: [
        { label: "Mujer", data: DATA.studiesMedians.Mujer, backgroundColor: "#db2777" },
        { label: "Hombre", data: DATA.studiesMedians.Hombre, backgroundColor: "#8b5cf6" }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  // 6. Regresión experiencia
  new Chart(document.getElementById("regChart"), {
    type: "line",
    data: {
      labels: DATA.regression.years.map((y) => `${y} años`),
      datasets: [
        { label: "Tendencia Mujer", data: DATA.regression.Mujer, borderColor: "#c9186b", tension: 0.2 },
        { label: "Tendencia Hombre", data: DATA.regression.Hombre, borderColor: "#7c3aed", borderDash: [5, 5], tension: 0.2 }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  document.getElementById("python-source").textContent = `ARCHIVO_2025 = '2025.2 - Sysarmy CLEAN.csv'
ARCHIVO_2020 = 'Sysarmy-2020-2.csv'
# Limpieza IQR (2025) y percentil 99.5 (2020) + IC 95% con t-student`;
});
