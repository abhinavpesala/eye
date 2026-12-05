import os
# ============================================================
# app.py
# EYE IMAGE ANALYSIS - GRADIO APPLICATION
# ============================================================

import gradio as gr

from inference import run_inference


# ------------------------------------------------------------
# APPLICATION FUNCTION
# ------------------------------------------------------------

def analyze_image(user_image):

    if user_image is None:
        return (
            None,
            None,
            {},
            "Please upload or capture an eye photograph."
        )

    try:

        result = run_inference(user_image)

        # Original uploaded image.
        original = result["original_image"]

        # Detected and standardized eye image.
        processed = result["processed_image"]

        # Structured quality information.
        report = {
            "Eye region detected": result["eye_detected"],
            "Crop status": result["crop_status"],
            "Image quality": result["quality"],
            "Prediction status": result["prediction_status"],
            "Clinical diopter estimate": None
        }

        status = """
### Image preprocessing completed

Your photograph was successfully processed.

**Current status:** The trained model inference
has not yet been connected.

**Clinical astigmatism result:** Not available.
A clinically calibrated model is required to
estimate astigmatism in diopters.
"""

        return (
            original,
            processed,
            report,
            status
        )

    except Exception as error:

        return (
            None,
            None,
            {"error": str(error)},
            f"### Image analysis could not be completed\n\n{error}"
        )


# ------------------------------------------------------------
# GRADIO INTERFACE
# ------------------------------------------------------------

with gr.Blocks(
    title="AI Eye Image Analysis",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # AI Eye Image Analysis

        ### Eye Photograph Processing and Morphology Research

        Upload a photograph of your eyes or capture one
        directly using your mobile camera.

        This application currently performs image
        preprocessing and quality assessment.
        """
    )

    with gr.Row():

        with gr.Column():

            input_image = gr.Image(
                label="Upload / Capture Eye Photograph",
                sources=["upload", "webcam"],
                type="numpy",
                height=350
            )

            analyze_button = gr.Button(
                "Analyze Eye Image",
                variant="primary"
            )

            clear_button = gr.ClearButton(
                components=[input_image]
            )

        with gr.Column():

            original_output = gr.Image(
                label="Original Photograph",
                interactive=False
            )

            processed_output = gr.Image(
                label="Preprocessed Eye Region",
                interactive=False
            )

    gr.Markdown("## Image Quality and Processing Report")

    quality_output = gr.JSON(
        label="Analysis Report"
    )

    status_output = gr.Markdown(
        label="Analysis Status"
    )

    analyze_button.click(
        fn=analyze_image,
        inputs=[input_image],
        outputs=[
            original_output,
            processed_output,
            quality_output,
            status_output
        ]
    )

    gr.Markdown(
        """
        ---

        **Research Disclaimer**

        Image quality and eye-region detection do not
        establish the presence or severity of astigmatism.

        This application does not currently provide
        clinical cylinder power, axis or diopter values.
        Clinical validation is required before such
        measurements can be reported.
        """
    )


# ------------------------------------------------------------
# LAUNCH APPLICATION
# ------------------------------------------------------------

if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(
            os.environ.get("PORT", 10000)
        )
    )
