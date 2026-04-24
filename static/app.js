const statusEl = document.getElementById("status");
const usersListEl = document.getElementById("usersList");

function setStatus(message, type = "") {
  statusEl.textContent = message;
  statusEl.className = "status";
  if (type) {
    statusEl.classList.add(type);
  }
}

async function refreshUsers() {
  const response = await fetch("/api/users");
  const payload = await response.json();
  if (!payload.ok) {
    return;
  }

  usersListEl.innerHTML = "";
  payload.users.forEach((user) => {
    const li = document.createElement("li");
    li.textContent = user;
    usersListEl.appendChild(li);
  });
}

async function submitForm(formId, endpoint) {
  const form = document.getElementById(formId);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const formData = new FormData(form);

    setStatus("Processing camera snapshot...");
    try {
      const response = await fetch(endpoint, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();

      if (payload.ok) {
        setStatus(payload.message, "ok");
        await refreshUsers();
      } else {
        setStatus(payload.message, "error");
      }
    } catch (error) {
      setStatus("Request failed. Check server logs.", "error");
    }
  });
}

submitForm("registerForm", "/api/register");
submitForm("loginForm", "/api/login");
