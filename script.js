async function runPrediction() {
    const resultElement = document.getElementById('resultText');
    resultElement.innerText = "Menghitung...";

    try {
        // 1. Ambil nilai dari input HTML
        const engine = parseFloat(document.getElementById('engine').value);
        const hp = parseFloat(document.getElementById('hp').value);
        const wheelbase = parseFloat(document.getElementById('wheelbase').value);
        const width = parseFloat(document.getElementById('width').value);
        const length = parseFloat(document.getElementById('length').value);
        const weight = parseFloat(document.getElementById('weight').value);
        const fuel_cap = parseFloat(document.getElementById('fuel_cap').value);
        const fuel_eff = parseFloat(document.getElementById('fuel_eff').value);

        // Pastikan urutannya SAMA PERSIS dengan saat dilatih di Python (8 fitur)
        const inputData = Float32Array.from([engine, hp, wheelbase, width, length, weight, fuel_cap, fuel_eff]);

        // 2. Load model ONNX (pastikan file car_price_model.onnx ada di folder yang sama)
        const session = await ort.InferenceSession.create('./car_price_model.onnx');

        // 3. Siapkan tensor dengan shape yang benar
        const tensor = new ort.Tensor('float32', inputData, [1, 8]);

        // 4. Masukkan ke dalam model ('float_input' adalah nama default input dari skl2onnx)
        const feeds = { float_input: tensor };
        const results = await session.run(feeds);

        // 5. Ambil hasil prediksi (biasanya output pertama)
        const outputName = session.outputNames;
        const predictedPriceInThousands = results[outputName].data;

        // 6. Konversi ke USD sesungguhnya (dikali 1000) dan format angkanya
        const finalPrice = predictedPriceInThousands * 1000;
        resultElement.innerText = `Estimasi Harga: USD ${finalPrice.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

    } catch (error) {
        console.error(error);
        resultElement.innerText = "Terjadi kesalahan pada model: " + error.message;
    }
}
