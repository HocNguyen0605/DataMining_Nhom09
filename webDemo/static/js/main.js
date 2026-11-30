(function () {
  const highBtn = document.getElementById("btn-fill-high");
  const lowBtn = document.getElementById("btn-fill-low");

  function setFormValues(values) {
    Object.entries(values).forEach(([key, val]) => {
      const el = document.getElementById(key);
      if (el) el.value = val;
    });
  }

  if (highBtn) {
    highBtn.addEventListener("click", () => {
      setFormValues({
        age: 34,
        job: "management",
        marital: "single",
        education: "tertiary",
        default: "no",
        balance: 3200,
        housing: "no",
        loan: "no",
        contact: "cellular",
        day: 12,
        month: "oct",
        duration: 480,
        campaign: 1,
        pdays: 90,
        previous: 2,
        poutcome: "success",
      });
    });
  }

  if (lowBtn) {
    lowBtn.addEventListener("click", () => {
      setFormValues({
        age: 44,
        job: "blue-collar",
        marital: "married",
        education: "secondary",
        default: "no",
        balance: 45,
        housing: "yes",
        loan: "yes",
        contact: "unknown",
        day: 18,
        month: "may",
        duration: 85,
        campaign: 5,
        pdays: -1,
        previous: 0,
        poutcome: "unknown",
      });
    });
  }
})();

