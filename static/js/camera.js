const video = document.getElementById("camera");

async function startCamera() {

    try {

        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "environment"
            },
            audio: false
        });

        video.srcObject = stream;

    } catch (error) {

        alert("Unable to access the camera.");

        console.error(error);

    }

}

startCamera();

function capturePhoto() {

    alert("Capture feature coming soon!");

}