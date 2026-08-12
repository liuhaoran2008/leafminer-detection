// 潜叶蝇检测 · 结果查看系统 前端逻辑
(function () {
  const confVal = document.getElementById("confVal");
  const confRange = document.getElementById("confRange");
  const statusSel = document.getElementById("statusSel");
  const deviceSel = document.getElementById("deviceSel");
  const listTotal = document.getElementById("listTotal");
  const listNav = document.getElementById("listNav");
  const itemsBox = document.getElementById("items");
  const emptyBox = document.getElementById("emptyBox");

  let dailyChart = null;
  let confChart = null;
  let page = 1;

  const confThresh = () => parseInt(confRange.value, 10) / 100;

  async function api(url, opts) {
    const resp = await fetch(url, opts);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    return resp.json();
  }

  async function loadStats() {
    const s = await api("/api/stats?conf=" + confThresh());
    document.getElementById("statTotal").textContent = s.total;
    document.getElementById("statDet").textContent = s.det_count;
    document.getElementById("statAcc").textContent =
      s.accuracy != null ? s.accuracy + "%" : "-";
    document.getElementById("statPending").textContent = s.pending;

    // 设备下拉
    const prev = deviceSel.value;
    deviceSel.innerHTML = '<option value="">全部</option>' +
      s.devices.map(d => `<option value="${d}">${d}</option>`).join("");
    deviceSel.value = prev;

    renderCharts(s);
  }

  function renderCharts(s) {
    const dailyCtx = document.getElementById("dailyChart");
    const confCtx = document.getElementById("confChart");
    const mk = (ctx) => ctx.getContext("2d");

    if (dailyChart) dailyChart.destroy();
    if (confChart) confChart.destroy();

    dailyChart = new Chart(mk(dailyCtx), {
      type: "bar",
      data: {
        labels: s.daily.map(d => d.date),
        datasets: [{ label: "检测次数", data: s.daily.map(d => d.count), backgroundColor: "#2563eb" }],
      },
      options: { responsive: true, plugins: { legend: { display: false } } },
    });

    const labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"];
    confChart = new Chart(mk(confCtx), {
      type: "bar",
      data: {
        labels,
        datasets: [{ label: "数量", data: s.conf_hist, backgroundColor: "#16a34a" }],
      },
      options: { responsive: true, plugins: { legend: { display: false } } },
    });
  }

  async function loadResults() {
    const q = new URLSearchParams({
      page, per: 20,
      conf: confThresh(),
      status: statusSel.value,
      device: deviceSel.value,
    });
    const r = await api("/api/results?" + q.toString());
    listTotal.textContent = r.total;
    emptyBox.style.display = r.items.length ? "none" : "block";

    const maxPage = Math.max(1, Math.ceil(r.total / r.per));
    listNav.textContent = `第 ${r.page}/${maxPage} 页`;
    listNav.innerHTML += ` <button class="btn small reset" data-page="${r.page-1}">上一页</button> ` +
      ` <button class="btn small reset" data-page="${r.page+1}">下一页</button>`;

    itemsBox.innerHTML = "";
    const tpl = document.getElementById("itemTpl");
    r.items.forEach(item => {
      const node = tpl.content.cloneNode(true);
      const img = node.querySelector("img");
      if (item.image) img.src = item.image;
      else img.alt = "无图";
      node.querySelector(".time").textContent = item.time;
      node.querySelector(".device").textContent = item.device;
      const badge = node.querySelector(".badge");
      badge.textContent = { pending: "待复核", confirmed: "已确认", false_alarm: "误检" }[item.status];
      badge.className = "badge status-badge " + item.status;
      node.querySelector(".det").textContent = item.num_det;
      node.querySelector(".conf").textContent = item.max_conf;
      node.querySelector(".note-box").textContent = item.note ? "备注：" + item.note : "";
      const buttons = node.querySelectorAll(".actions .btn");
      buttons.forEach(b => {
        b.addEventListener("click", async () => {
          await api("/api/review/" + item.id, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ status: b.dataset.status }),
          });
          loadStats();
          loadResults();
        });
      });
      itemsBox.appendChild(node);
    });
  }

  function bindEvents() {
    confRange.addEventListener("input", () => {
      confVal.textContent = Math.round(confThresh() * 100) + "%";
      page = 1; loadStats(); loadResults();
    });
    statusSel.addEventListener("change", () => { page = 1; loadResults(); });
    deviceSel.addEventListener("change", () => { page = 1; loadResults(); });
    document.getElementById("refreshBtn").addEventListener("click", () => { loadStats(); loadResults(); });
    listNav.addEventListener("click", (e) => {
      if (e.target.dataset.page !== undefined) {
        page = Math.max(1, parseInt(e.target.dataset.page, 10));
        loadResults();
      }
    });
    document.querySelectorAll(".exports .btn").forEach(b => {
      b.addEventListener("click", () => {
        const fmt = b.dataset.export;
        const url = fmt === "images" ? "/api/export_images" : `/api/export?format=${fmt}&conf=${confThresh()}`;
        window.open(url, "_blank");
      });
    });
  }

  async function boot() {
    confVal.textContent = Math.round(confThresh() * 100) + "%";
    bindEvents();
    try {
      await loadStats();
      await loadResults();
      document.getElementById("connDot").parentElement.classList.add("on");
      document.getElementById("connText").textContent = "已连接";
    } catch (e) {
      document.getElementById("connDot").parentElement.classList.add("off");
      document.getElementById("connText").textContent = "服务器未连接";
    }
    setInterval(() => { loadStats(); loadResults(); }, 8000);
  }

  boot();
})();
