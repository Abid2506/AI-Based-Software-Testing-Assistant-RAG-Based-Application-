
const pdfFile = document.getElementById("pdfFile");

pdfFile.addEventListener("change", function () {

    const fileName = this.files[0]
        ? this.files[0].name
        : "No file selected";

    document.getElementById("fileName").textContent = fileName;

});


async function uploadPDF() {

    const file = pdfFile.files[0];

    const status = document.getElementById("uploadStatus");
    const button = document.getElementById("uploadBtn");

    if (!file) {
        status.textContent = "Please select a PDF first.";
        return;
    }

    const formData = new FormData();

    formData.append("file", file);

    button.disabled = true;
    button.textContent = "Processing...";

    status.textContent = "Uploading and generating embeddings...";

    try {

        const response = await fetch("/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Upload failed");
        }

        status.textContent =
            data.message + " Total chunks: " + data.chunks;

    } catch (error) {

        status.textContent = "Error: " + error.message;

    } finally {

        button.disabled = false;
        button.textContent = "Upload Document";

    }

}


function addMessage(message, type) {

    const chatBox = document.getElementById("chatBox");

    const div = document.createElement("div");

    div.className = "message " + type;

    // textContent prevents AI output from being interpreted as HTML.
    div.textContent = message;

    chatBox.appendChild(div);

    chatBox.scrollTop = chatBox.scrollHeight;

}


async function sendMessage() {

    const input = document.getElementById("question");
    const button = document.getElementById("sendBtn");

    const question = input.value.trim();

    if (!question) return;

    addMessage(question, "user");

    input.value = "";

    button.disabled = true;
    button.textContent = "Thinking...";

    try {

        const response = await fetch("/chat", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                question: question
            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Something went wrong");
        }

        let answer = data.answer;

        if (data.sources && data.sources.length > 0) {

            const uniqueSources = [];

            data.sources.forEach(source => {

                const key = source.document + "-" + source.page;

                if (!uniqueSources.some(item => item.key === key)) {
                    uniqueSources.push({
                        key: key,
                        text: source.document + " (Page " + source.page + ")"
                    });
                }

            });

            answer += "\n\nSources:\n";

            answer += uniqueSources
                .map(source => source.text)
                .join("\n");

        }

        addMessage(answer, "bot");

    } catch (error) {

        addMessage("Error: " + error.message, "bot");

    } finally {

        button.disabled = false;
        button.textContent = "Send";
        input.focus();

    }

}


// Send question using Enter key

document.getElementById("question").addEventListener(
    "keydown",
    function(event) {

        if (event.key === "Enter") {
            sendMessage();
        }

    }
);
