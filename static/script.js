// Validates client forms ahead of payload handshakes to ensure no negative numbers cross bounds
document.addEventListener('DOMContentLoaded', () => {
    const medicalForm = document.querySelector('form');
    if (medicalForm) {
        medicalForm.addEventListener('submit', (event) => {
            const ageInput = document.getElementById('age').value;
            const cholesterolInput = document.getElementById('chol').value;

            if (ageInput <= 0 || cholesterolInput < 0) {
                alert('Please submit structurally valid medical entries.');
                event.preventDefault(); // Prevents form from sending
            }
        });
    }
});