package com.handdetectionapp

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

data class PalmBox(
    val centerX: Float,
    val centerY: Float,
    val width: Float,
    val height: Float,
    val score: Float,
    val rotation: Float,
    val wristX: Float,
    val wristY: Float,
    val middleX: Float,
    val middleY: Float
)

class PalmDetector(context: Context) {

    companion object {
        private const val TAG = "PalmDetector"

        private const val INPUT_SIZE = 192
        private const val NUM_ANCHORS = 2016

        private const val SCORE_THRESHOLD = 0.50f

        private const val X_SCALE = 192.0f
        private const val Y_SCALE = 192.0f
        private const val W_SCALE = 192.0f
        private const val H_SCALE = 192.0f
    }

    private val interpreter: Interpreter
    private val anchors: List<FloatArray>

    init {
        interpreter = Interpreter(loadModel(context))
        anchors = generateAnchors()

        val inputTensor = interpreter.getInputTensor(0)

        Log.d(
            TAG,
            "PALM Input tensor shape: ${
                inputTensor.shape().joinToString()
            }"
        )

        Log.d(
            TAG,
            "PALM Input tensor type: ${inputTensor.dataType()}"
        )

        Log.d(
            TAG,
            "PALM Output tensor count: ${interpreter.outputTensorCount}"
        )

        for (i in 0 until interpreter.outputTensorCount) {
            val tensor = interpreter.getOutputTensor(i)

            Log.d(
                TAG,
                "PALM Output $i shape: ${
                    tensor.shape().joinToString()
                }, type: ${tensor.dataType()}, name: ${tensor.name()}"
            )
        }

        Log.d(
            TAG,
            "PalmDetector initialized. Anchor count: ${anchors.size}"
        )

        require(anchors.size == NUM_ANCHORS) {
            "Expected $NUM_ANCHORS anchors but generated ${anchors.size}"
        }
    }

    /**
     * Loads palm_detection.tflite from:
     *
     * android/app/src/main/assets/palm_detection.tflite
     */
    private fun loadModel(context: Context): MappedByteBuffer {

        val fileDescriptor =
            context.assets.openFd("palm_detection.tflite")

        val inputStream = fileDescriptor.createInputStream()

        val fileChannel = inputStream.channel

        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )
    }

    /**
     * Generates the 2016 palm detector anchors.
     *
     * 24 x 24 x 2 = 1152
     * 12 x 12 x 2 = 288
     * 12 x 12 x 2 = 288
     * 12 x 12 x 2 = 288
     *
     * Total = 2016
     */
    private fun generateAnchors(): List<FloatArray> {

        val result = ArrayList<FloatArray>(NUM_ANCHORS)

        val strides = listOf(
            8,
            16,
            16,
            16
        )

        val anchorsPerLocation = 2

        for (stride in strides) {

            val featureMapSize = INPUT_SIZE / stride

            for (y in 0 until featureMapSize) {

                for (x in 0 until featureMapSize) {

                    val xCenter =
                        (x + 0.5f) / featureMapSize.toFloat()

                    val yCenter =
                        (y + 0.5f) / featureMapSize.toFloat()

                    repeat(anchorsPerLocation) {

                        /*
                         * Anchor format:
                         *
                         * [centerX, centerY]
                         *
                         * Coordinates normalized 0..1.
                         */
                        result.add(
                            floatArrayOf(
                                xCenter,
                                yCenter
                            )
                        )
                    }
                }
            }
        }

        return result
    }

    /**
     * Runs palm detection on a camera Bitmap.
     *
     * Returns the highest-confidence palm detection.
     */
    fun detect(bitmap: Bitmap): PalmBox? {

        if (bitmap.isRecycled) {
            Log.w(TAG, "Bitmap is recycled")
            return null
        }

        /*
         * Resize camera frame to model input size.
         */
        val resized = Bitmap.createScaledBitmap(
            bitmap,
            INPUT_SIZE,
            INPUT_SIZE,
            true
        )

        /*
         * RGB float input:
         *
         * Shape:
         * [1, 192, 192, 3]
         *
         * Range:
         * [0, 1]
         */
        val inputBuffer =
            ByteBuffer.allocateDirect(
                4 * INPUT_SIZE * INPUT_SIZE * 3
            )

        inputBuffer.order(ByteOrder.nativeOrder())

        val pixels =
            IntArray(INPUT_SIZE * INPUT_SIZE)

        resized.getPixels(
            pixels,
            0,
            INPUT_SIZE,
            0,
            0,
            INPUT_SIZE,
            INPUT_SIZE
        )

        for (pixel in pixels) {

            val red =
                (pixel shr 16) and 0xFF

            val green =
                (pixel shr 8) and 0xFF

            val blue =
                pixel and 0xFF

            /*
             * IMPORTANT:
             *
             * Palm model expects [0,1]
             */
            inputBuffer.putFloat(
                red / 255.0f
            )

            inputBuffer.putFloat(
                green / 255.0f
            )

            inputBuffer.putFloat(
                blue / 255.0f
            )
        }

        /*
         * Reset buffer position before inference.
         */
        inputBuffer.rewind()

        /*
         * Output tensors:
         *
         * Output 0:
         * [1, 2016, 18]
         *
         * Output 1:
         * [1, 2016, 1]
         */
        val regressors =
            Array(1) {
                Array(NUM_ANCHORS) {
                    FloatArray(18)
                }
            }

        val scores =
            Array(1) {
                Array(NUM_ANCHORS) {
                    FloatArray(1)
                }
            }

        val outputs =
            HashMap<Int, Any>()

        outputs[0] = regressors
        outputs[1] = scores

        /*
         * Run TensorFlow Lite.
         */
        interpreter.runForMultipleInputsOutputs(
            arrayOf(inputBuffer),
            outputs
        )

        /*
         * Find highest confidence detection.
         */
        var bestScore = 0.0f
        var bestIndex = -1

        for (i in 0 until NUM_ANCHORS) {

            val rawScore =
                scores[0][i][0]

            /*
             * Convert raw logit -> probability.
             */
            val score =
                sigmoid(rawScore)

            if (score > bestScore) {

                bestScore = score
                bestIndex = i
            }
        }

        Log.d(
            TAG,
            "Best palm score: $bestScore at anchor $bestIndex"
        )

        /*
         * No reliable palm found.
         */
        if (
            bestIndex < 0 ||
            bestScore < SCORE_THRESHOLD
        ) {

            Log.d(
                TAG,
                "No palm detected. score=$bestScore"
            )

            return null
        }

        /*
         * Get selected anchor.
         */
        val anchor =
            anchors[bestIndex]

        /*
         * Get 18 regression values.
         */
        val box =
            regressors[0][bestIndex]

        Log.d(
            TAG,
            "RAW box values: ${
                box.joinToString()
            }"
        )

        Log.d(
            TAG,
            "Anchor: ${
                anchor[0]
            }, ${
                anchor[1]
            }"
        )

        /*
         * ------------------------------------------------
         * Decode bounding box
         * ------------------------------------------------
         *
         * MediaPipe style:
         *
         * centerX =
         *     rawX / X_SCALE + anchorX
         *
         * centerY =
         *     rawY / Y_SCALE + anchorY
         *
         * width =
         *     rawW / W_SCALE
         *
         * height =
         *     rawH / H_SCALE
         */

        val centerX =
            box[0] / X_SCALE + anchor[0]

        val centerY =
            box[1] / Y_SCALE + anchor[1]

        val width =
            box[2] / W_SCALE

        val height =
            box[3] / H_SCALE

        /*
         * ------------------------------------------------
         * Decode keypoints
         * ------------------------------------------------
         *
         * 18 values:
         *
         * 0-3:
         * bounding box
         *
         * 4-17:
         * 7 keypoints
         *
         * Each keypoint = X,Y
         *
         * keypoint 0 = wrist
         * keypoint 1 = MCP / middle finger region
         */

        val wristX =
            box[4] / X_SCALE + anchor[0]

        val wristY =
            box[5] / Y_SCALE + anchor[1]

        val middleX =
            box[6] / X_SCALE + anchor[0]

        val middleY =
            box[7] / Y_SCALE + anchor[1]

        /*
         * ------------------------------------------------
         * Calculate hand rotation
         * ------------------------------------------------
         */

        val dx =
            middleX - wristX

        val dy =
            middleY - wristY

        val rawAngle =
            atan2(
                -dy,
                dx
            )

        val targetAngle =
            (Math.PI / 2.0).toFloat()

        var rotation =
            targetAngle - rawAngle

        while (rotation > Math.PI) {
            rotation -=
                (2.0 * Math.PI).toFloat()
        }

        while (rotation < -Math.PI) {
            rotation +=
                (2.0 * Math.PI).toFloat()
        }

        /*
         * Clamp box values.
         *
         * Prevents invalid coordinates from
         * escaping the normalized image.
         */

        val safeCenterX =
            centerX.coerceIn(0.0f, 1.0f)

        val safeCenterY =
            centerY.coerceIn(0.0f, 1.0f)

        val safeWidth =
            width.coerceIn(0.0f, 1.0f)

        val safeHeight =
            height.coerceIn(0.0f, 1.0f)

        val safeWristX =
            wristX.coerceIn(0.0f, 1.0f)

        val safeWristY =
            wristY.coerceIn(0.0f, 1.0f)

        val safeMiddleX =
            middleX.coerceIn(0.0f, 1.0f)

        val safeMiddleY =
            middleY.coerceIn(0.0f, 1.0f)

        val rotationDegrees =
            Math.toDegrees(
                rotation.toDouble()
            )

        Log.d(
            TAG,
            "Palm detected!"
        )

        Log.d(
            TAG,
            "Center: ($safeCenterX, $safeCenterY)"
        )

        Log.d(
            TAG,
            "Size: ($safeWidth, $safeHeight)"
        )

        Log.d(
            TAG,
            "Wrist: ($safeWristX, $safeWristY)"
        )

        Log.d(
            TAG,
            "Middle: ($safeMiddleX, $safeMiddleY)"
        )

        Log.d(
            TAG,
            "Rotation: $rotationDegrees degrees"
        )

        Log.d(
            TAG,
            "Confidence: $bestScore"
        )

        /*
         * Clean temporary bitmap.
         */
        if (resized !== bitmap) {
            resized.recycle()
        }

        return PalmBox(
            centerX = safeCenterX,
            centerY = safeCenterY,
            width = safeWidth,
            height = safeHeight,
            score = bestScore,
            rotation = rotation,
            wristX = safeWristX,
            wristY = safeWristY,
            middleX = safeMiddleX,
            middleY = safeMiddleY
        )
    }

    /**
     * Sigmoid:
     *
     * raw model score -> 0..1
     */
    private fun sigmoid(value: Float): Float {

        return if (value >= 0.0f) {

            1.0f /
                (1.0f + exp(-value))

        } else {

            val expValue =
                exp(value)

            expValue /
                (1.0f + expValue)
        }
    }

    /**
     * Optional helper for future crop code.
     */
    fun getCropBounds(
        palm: PalmBox,
        imageWidth: Int,
        imageHeight: Int
    ): FloatArray {

        val centerX =
            palm.centerX * imageWidth

        val centerY =
            palm.centerY * imageHeight

        val width =
            palm.width * imageWidth

        val height =
            palm.height * imageHeight

        val left =
            max(
                0.0f,
                centerX - width / 2.0f
            )

        val top =
            max(
                0.0f,
                centerY - height / 2.0f
            )

        val right =
            min(
                imageWidth.toFloat(),
                centerX + width / 2.0f
            )

        val bottom =
            min(
                imageHeight.toFloat(),
                centerY + height / 2.0f
            )

        return floatArrayOf(
            left,
            top,
            right,
            bottom
        )
    }
}