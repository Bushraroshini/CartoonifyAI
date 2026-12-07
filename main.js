// Main JavaScript file

document.addEventListener('DOMContentLoaded', function() {
    console.log('AI Transformation Tool loaded');
});

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (file) {
        console.log('File selected:', file.name);
    }
}
