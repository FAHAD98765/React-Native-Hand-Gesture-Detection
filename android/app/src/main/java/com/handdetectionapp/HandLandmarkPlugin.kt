package com.handdetectionapp

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.util.Log

import com.mrousavy.camera.frameprocessors.Frame
import com.mrousavy.camera.frameprocessors.FrameProcessorPlugin
import com.mrousavy.camera.frameprocessors.VisionCameraProxy

import org.tensorflow.lite.Interpreter

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

import kotlin.math.max
import kotlin.math.min


class HandLandmarkPlugin(
    proxy: VisionCameraProxy,
    options: Map<String, Any>?
) : FrameProcessorPlugin() {

    companion object {

        private const val TAG = "HandLandmarkPlugin"

        private const val INPUT_SIZE = 224

        private const val LANDMARK_COUNT = 21

        /*
         * Palm box -> complete hand ROI.
         */
        private const val CROP_EXPANSION = 2.8f

        /*
         * Landmark confidence.
         */
        private const val LANDMARK_THRESHOLD = 0.50f
    }

    private var interpreter: Interpreter? = null

    private var palmDetector: PalmDetector? = null


    // =========================================================
    // INITIALIZATION
    // =========================================================

    init {

        // -----------------------------
        // Palm detector
        // -----------------------------

        try {

            palmDetector = PalmDetector(proxy.context)

            Log.d(
                TAG,
                "PalmDetector initialized successfully"
            )

        } catch (e: Exception) {

            Log.e(
                TAG,
                "PalmDetector initialization failed: ${e.message}",
                e
            )
        }


        // -----------------------------
        // Landmark model
        // -----------------------------

        try {

            Log.d(
                TAG,
                "Loading hand_landmark.tflite..."
            )

            val assetManager = proxy.context.assets

            val fd =
                assetManager.openFd(
                    "hand_landmark.tflite"
                )

            val inputStream =
                fd.createInputStream()

            val fileChannel =
                inputStream.channel

            val modelBuffer: MappedByteBuffer =
                fileChannel.map(
                    FileChannel.MapMode.READ_ONLY,
                    fd.startOffset,
                    fd.declaredLength
                )

            interpreter =
                Interpreter(modelBuffer)

            Log.d(
                TAG,
                "Hand landmark model loaded!"
            )

            Log.d(
                TAG,
                "Input: ${
                    interpreter
                        ?.getInputTensor(0)
                        ?.shape()
                        ?.contentToString()
                }"
            )

        } catch (e: Exception) {

            Log.e(
                TAG,
                "Failed loading landmark model: ${e.message}",
                e
            )
        }
    }


    // =========================================================
    // CALLBACK
    // =========================================================

    override fun callback(
        frame: Frame,
        arguments: Map<String, Any>?
    ): Any? {

        try {

            val landmarkInterpreter =
                interpreter ?: return emptyResult()


            // =================================================
            // 1. CAMERA FRAME -> BITMAP
            // =================================================

            val bitmap =
                imageToBitmap(frame)
                    ?: return emptyResult()


            // =================================================
            // 2. PALM DETECTION
            // =================================================

            val palm =
                palmDetector?.detect(bitmap)
                    ?: return emptyResult()


            Log.d(
                TAG,
                "Palm found: ${palm.score}"
            )


            // =================================================
            // 3. CREATE HAND ROI
            // =================================================

            val cropInfo =
                cropHandRegion(
                    bitmap,
                    palm
                )
                    ?: return emptyResult()


            // =================================================
            // 4. RESIZE ROI
            // =================================================

            val resized =
                Bitmap.createScaledBitmap(
                    cropInfo.bitmap,
                    INPUT_SIZE,
                    INPUT_SIZE,
                    true
                )


            // =================================================
            // 5. CREATE INPUT
            // =================================================

            val input =
                bitmapToByteBuffer(resized)


            // =================================================
            // 6. OUTPUT ARRAYS
            // =================================================

            val landmarksOutput =
                Array(1) {
                    FloatArray(63)
                }

            val handFlagOutput =
                Array(1) {
                    FloatArray(1)
                }

            val handednessOutput =
                Array(1) {
                    FloatArray(1)
                }


            val outputs =
                HashMap<Int, Any>()

            outputs[0] = landmarksOutput
            outputs[1] = handFlagOutput
            outputs[2] = handednessOutput


            // =================================================
            // 7. RUN LANDMARK MODEL
            // =================================================

            landmarkInterpreter.runForMultipleInputsOutputs(
                arrayOf(input),
                outputs
            )


            // =================================================
            // 8. CONFIDENCE
            // =================================================

            val confidence =
                handFlagOutput[0][0]


            if (confidence < LANDMARK_THRESHOLD) {

                return emptyResult()
            }


            // =================================================
            // 9. LANDMARKS
            // =================================================

            val rawLandmarks =
                landmarksOutput[0]


            val landmarksList =
                ArrayList<Map<String, Double>>()


            for (i in 0 until LANDMARK_COUNT) {

                val rawX =
                    rawLandmarks[i * 3]

                val rawY =
                    rawLandmarks[i * 3 + 1]

                val rawZ =
                    rawLandmarks[i * 3 + 2]


                // ---------------------------------------------
                // Landmark model coordinates
                // ---------------------------------------------

                val localX =
                    rawX / INPUT_SIZE.toFloat()

                val localY =
                    rawY / INPUT_SIZE.toFloat()

                val localZ =
                    rawZ / INPUT_SIZE.toFloat()


                // ---------------------------------------------
                // Rotated crop -> original frame
                // ---------------------------------------------

                val mapped =
                    mapLandmarkToFullFrame(
                        localX,
                        localY,
                        cropInfo,
                        bitmap.width,
                        bitmap.height
                    )


                var x =
                    mapped.first

                val y =
                    mapped.second


                // =================================================
                // IMPORTANT:
                //
                // Front camera preview is mirrored.
                //
                // Model frame and React Native preview are NOT
                // necessarily using the same horizontal coordinate.
                //
                // Mirror X here.
                // =================================================

                x =
                    1f - x


                val point =
                    HashMap<String, Double>()

                point["x"] =
                    x.coerceIn(0f, 1f).toDouble()

                point["y"] =
                    y.coerceIn(0f, 1f).toDouble()

                point["z"] =
                    localZ.toDouble()


                landmarksList.add(point)
            }


            // =================================================
            // 10. RESULT
            // =================================================

            val result =
                HashMap<String, Any>()

            result["landmarks"] =
                landmarksList

            result["confidence"] =
                confidence.toDouble()

            result["handedness"] =
                handednessOutput[0][0].toDouble()

            result["palmScore"] =
                palm.score.toDouble()


            return result


        } catch (e: Exception) {

            Log.e(
                TAG,
                "Callback error: ${e.message}",
                e
            )

            return emptyResult()
        }
    }


    // =========================================================
    // EMPTY RESULT
    // =========================================================

    private fun emptyResult():
        Map<String, Any> {

        val result =
            HashMap<String, Any>()

        result["landmarks"] =
            ArrayList<Map<String, Double>>()

        result["confidence"] =
            0.0

        result["handedness"] =
            0.0

        result["palmScore"] =
            0.0

        return result
    }


    // =========================================================
    // CROP INFO
    // =========================================================

    data class CropInfo(

        val bitmap: Bitmap,

        val left: Int,

        val top: Int,

        val size: Int,

        val rotationDegrees: Float
    )


    // =========================================================
    // CROP HAND
    // =========================================================

    private fun cropHandRegion(
        bitmap: Bitmap,
        palm: PalmBox
    ): CropInfo? {

        try {

            val imageWidth =
                bitmap.width

            val imageHeight =
                bitmap.height


            // ---------------------------------------------
            // Palm center
            // ---------------------------------------------

            val centerX =
                palm.centerX * imageWidth

            val centerY =
                palm.centerY * imageHeight


            // ---------------------------------------------
            // Palm size
            // ---------------------------------------------

            val palmWidth =
                palm.width * imageWidth

            val palmHeight =
                palm.height * imageHeight


            val palmSize =
                max(
                    palmWidth,
                    palmHeight
                )


            // ---------------------------------------------
            // Expand to complete hand
            // ---------------------------------------------

            var cropSize =
                (palmSize * CROP_EXPANSION)
                    .toInt()


            cropSize =
                max(
                    cropSize,
                    64
                )


            cropSize =
                min(
                    cropSize,
                    min(
                        imageWidth,
                        imageHeight
                    )
                )


            if (cropSize <= 0) {
                return null
            }


            // ---------------------------------------------
            // Crop position
            // ---------------------------------------------

            var left =
                (centerX - cropSize / 2f)
                    .toInt()

            var top =
                (centerY - cropSize / 2f)
                    .toInt()


            left =
                left.coerceIn(
                    0,
                    imageWidth - cropSize
                )

            top =
                top.coerceIn(
                    0,
                    imageHeight - cropSize
                )


            // ---------------------------------------------
            // Create crop
            // ---------------------------------------------

            val cropped =
                Bitmap.createBitmap(
                    bitmap,
                    left,
                    top,
                    cropSize,
                    cropSize
                )


            // =================================================
            // ROTATION
            // =================================================

            val rotationDegrees =
                Math.toDegrees(
                    (-palm.rotation).toDouble()
                ).toFloat()


            val matrix =
                Matrix()

            matrix.postRotate(
                rotationDegrees,
                cropSize / 2f,
                cropSize / 2f
            )


            val rotated =
                Bitmap.createBitmap(
                    cropSize,
                    cropSize,
                    Bitmap.Config.ARGB_8888
                )


            val canvas =
                Canvas(rotated)

            val paint =
                Paint(
                    Paint.ANTI_ALIAS_FLAG or
                        Paint.FILTER_BITMAP_FLAG
                )


            canvas.drawBitmap(
                cropped,
                matrix,
                paint
            )


            if (
                cropped !== bitmap &&
                !cropped.isRecycled
            ) {

                cropped.recycle()
            }


            Log.d(
                TAG,
                "ROI: left=$left top=$top size=$cropSize rotation=$rotationDegrees"
            )


            return CropInfo(
                bitmap = rotated,
                left = left,
                top = top,
                size = cropSize,
                rotationDegrees = rotationDegrees
            )


        } catch (e: Exception) {

            Log.e(
                TAG,
                "Crop error: ${e.message}",
                e
            )

            return null
        }
    }


    // =========================================================
    // MAP LANDMARK -> FULL FRAME
    // =========================================================

    private fun mapLandmarkToFullFrame(
        localX: Float,
        localY: Float,
        cropInfo: CropInfo,
        imageWidth: Int,
        imageHeight: Int
    ): Pair<Float, Float> {

        val px =
            localX * cropInfo.size

        val py =
            localY * cropInfo.size


        val center =
            cropInfo.size / 2f


        // ---------------------------------------------
        // Undo crop rotation
        // ---------------------------------------------

        val angle =
            Math.toRadians(
                (-cropInfo.rotationDegrees).toDouble()
            )


        val cosA =
            Math.cos(angle).toFloat()

        val sinA =
            Math.sin(angle).toFloat()


        val dx =
            px - center

        val dy =
            py - center


        val originalX =
            dx * cosA -
                dy * sinA +
                center


        val originalY =
            dx * sinA +
                dy * cosA +
                center


        val fullX =
            cropInfo.left + originalX

        val fullY =
            cropInfo.top + originalY


        val normalizedX =
            (fullX / imageWidth)
                .coerceIn(0f, 1f)

        val normalizedY =
            (fullY / imageHeight)
                .coerceIn(0f, 1f)


        return Pair(
            normalizedX,
            normalizedY
        )
    }


    // =========================================================
    // IMAGE -> BITMAP
    // =========================================================

    private fun imageToBitmap(
        frame: Frame
    ): Bitmap? {

        try {

            val image: Image =
                frame.image


            val yBuffer =
                image.planes[0].buffer

            val uBuffer =
                image.planes[1].buffer

            val vBuffer =
                image.planes[2].buffer


            val ySize =
                yBuffer.remaining()

            val uSize =
                uBuffer.remaining()

            val vSize =
                vBuffer.remaining()


            val nv21 =
                ByteArray(
                    ySize + uSize + vSize
                )


            yBuffer.get(
                nv21,
                0,
                ySize
            )

            vBuffer.get(
                nv21,
                ySize,
                vSize
            )

            uBuffer.get(
                nv21,
                ySize + vSize,
                uSize
            )


            val yuv =
                YuvImage(
                    nv21,
                    ImageFormat.NV21,
                    image.width,
                    image.height,
                    null
                )


            val output =
                ByteArrayOutputStream()


            yuv.compressToJpeg(
                Rect(
                    0,
                    0,
                    image.width,
                    image.height
                ),
                85,
                output
            )


            var bitmap =
                BitmapFactory.decodeByteArray(
                    output.toByteArray(),
                    0,
                    output.size()
                )


            if (bitmap == null) {
                return null
            }


            // ---------------------------------------------
            // Frame orientation
            // ---------------------------------------------

            val rotation =
                when (
                    frame.orientation.toString()
                ) {

                    "ROTATION_90" -> 90f

                    "ROTATION_180" -> 180f

                    "ROTATION_270" -> 270f

                    else -> 0f
                }


            if (rotation != 0f) {

                val matrix =
                    Matrix()

                matrix.postRotate(
                    rotation
                )


                val rotated =
                    Bitmap.createBitmap(
                        bitmap,
                        0,
                        0,
                        bitmap.width,
                        bitmap.height,
                        matrix,
                        true
                    )


                if (
                    rotated !== bitmap &&
                    !bitmap.isRecycled
                ) {

                    bitmap.recycle()
                }


                bitmap =
                    rotated
            }


            return bitmap


        } catch (e: Exception) {

            Log.e(
                TAG,
                "imageToBitmap error: ${e.message}",
                e
            )

            return null
        }
    }


    // =========================================================
    // BITMAP -> TENSOR
    // =========================================================

    private fun bitmapToByteBuffer(
        bitmap: Bitmap
    ): ByteBuffer {

        val buffer =
            ByteBuffer.allocateDirect(
                4 *
                    INPUT_SIZE *
                    INPUT_SIZE *
                    3
            )

        buffer.order(
            ByteOrder.nativeOrder()
        )


        val pixels =
            IntArray(
                INPUT_SIZE *
                    INPUT_SIZE
            )


        bitmap.getPixels(
            pixels,
            0,
            INPUT_SIZE,
            0,
            0,
            INPUT_SIZE,
            INPUT_SIZE
        )


        var index = 0


        for (y in 0 until INPUT_SIZE) {

            for (x in 0 until INPUT_SIZE) {

                val pixel =
                    pixels[index++]


                val r =
                    (pixel shr 16) and 0xFF

                val g =
                    (pixel shr 8) and 0xFF

                val b =
                    pixel and 0xFF


                buffer.putFloat(
                    r / 255f
                )

                buffer.putFloat(
                    g / 255f
                )

                buffer.putFloat(
                    b / 255f
                )
            }
        }


        buffer.rewind()

        return buffer
    }
}