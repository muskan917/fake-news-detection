const box = document.getElementById("news");
const count = document.getElementById("count");
const update = () => { count.textContent = box.value.length + " characters (minimum 20)"; };
box.addEventListener("input", update);
update();
