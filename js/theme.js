// Light/dark toggle, identical to the Hugo Profile theme of aupeka.github.io:
// "dark" class on <html> and <body>, choice stored under the "pref-theme" key.
// The initial theme is applied by the inline script in the <head> of index.html.
(function () {
  var button = document.getElementById("theme-toggle");
  if (!button) return;

  button.addEventListener("click", function () {
    var dark = !document.body.classList.contains("dark");
    document.documentElement.classList.toggle("dark", dark);
    document.body.classList.toggle("dark", dark);
    try {
      localStorage.setItem("pref-theme", dark ? "dark" : "light");
    } catch (e) {
      // Storage unavailable: the toggle still works for this page.
    }
  });
})();
