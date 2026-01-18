// QUICK RUN DOWN OF CHANGES: (For easier reporting)
// Instead of remaking the interpreter every iteration in the loop we do it on onCreate *
// We add a function that checks if the volume is high enough to actually measure, instead of calculating it in every case *
// We create one MFCC object instead of calling computeBuffer a bunch of times in the while loop and remaking it every time *
// We create tensor buffers in onCreate instead of in the while loop *
// The while loop is creating a new temporary buffer every iteration, we now reuse them *

package com.example.speechrecognitionapp

import android.Manifest
import android.app.*
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.media.*
import android.os.Binder
import android.os.IBinder
import android.util.Log
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.google.firebase.database.DatabaseReference
import com.google.firebase.database.FirebaseDatabase
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.TensorProcessor
import org.tensorflow.lite.support.label.TensorLabel
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.util.Collections


class AudioRecordingService : Service() {

    companion object {

        @Volatile private var inferCount = 0
        @Volatile private var gatePassCount = 0
        @Volatile private var windowCount = 0
        private var lastStatsLogMs = 0L

        // we are saving detections to phone's internal storage and uploading them once a day
        private const val LOCAL_LOG_FILE = "detections.jsonl"
        private const val PREFS_NAME = "upload_prefs"
        private const val KEY_LAST_UPLOAD_MS = "last_upload_ms"
        private const val UPLOAD_INTERVAL_MS = 24L * 60L * 60L * 1000L

        private val TAG = AudioRecordingService::class.simpleName

        private const val SAMPLE_RATE = 16000
        private const val AUDIO_CHANNELS = AudioFormat.CHANNEL_IN_MONO
        private const val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT
        private const val AUDIO_INPUT = MediaRecorder.AudioSource.MIC

        private const val DESIRED_LENGTH_SECONDS = 1
        private const val RECORDING_LENGTH = SAMPLE_RATE * DESIRED_LENGTH_SECONDS

        private const val NUM_MFCC = 13

        private const val CHANNEL_ID = "word_recognition"
        private const val NOTIFICATION_ID = 202

        private const val NOTIF_COOLDOWN_MS = 750L

        private const val FIREBASE_DB_URL = "https://speechrecognitionapp1-default-rtdb.firebaseio.com"
    }

    private var detectionsRef: DatabaseReference? = null

    private var energyThreshold = 0.01
    private var probabilityThreshold = 0.002f
    private var windowSize = SAMPLE_RATE / 2
    private var topK = 3

    private var recordingBufferSize = 0
    private var audioRecord: AudioRecord? = null
    private var audioRecordingThread: Thread? = null

    @Volatile
    var isRecording: Boolean = false

    private var recordingBuffer: DoubleArray = DoubleArray(RECORDING_LENGTH)
    private lateinit var readBuffer: ShortArray

    private val mfccConvert = MFCC().apply {
        setSampleRate(SAMPLE_RATE)
        setN_mfcc(NUM_MFCC)
    }

    private var interpreter: Interpreter? = null
    private var axisLabels: List<String>? = null
    private val probabilityProcessor: TensorProcessor = TensorProcessor.Builder().build()
    private var imageInputBuffer: TensorBuffer? = null
    private var outputTensorBuffer: TensorBuffer? = null

    private var notificationBuilder: NotificationCompat.Builder? = null
    private var isBackground = true
    private var lastNotifMs = 0L

    private var callback: RecordingCallback? = null

    inner class RunServiceBinder : Binder() {
        val service: AudioRecordingService
            get() = this@AudioRecordingService
    }

    private val serviceBinder = RunServiceBinder()

    override fun onCreate() {
        super.onCreate()
        Log.d(TAG, "Creating service")

        createNotificationChannel()

        detectionsRef = FirebaseDatabase
            .getInstance(FIREBASE_DB_URL)
            .getReference("detections")
        uploadQueuedIfDue()

        recordingBufferSize = AudioRecord.getMinBufferSize(SAMPLE_RATE, AUDIO_CHANNELS, AUDIO_FORMAT)
        if (recordingBufferSize <= 0) recordingBufferSize = SAMPLE_RATE

        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            Log.e(TAG, "RECORD_AUDIO permission missing")
            return
        }

        audioRecord = AudioRecord(AUDIO_INPUT, SAMPLE_RATE, AUDIO_CHANNELS, AUDIO_FORMAT, recordingBufferSize)
        readBuffer = ShortArray(recordingBufferSize)

        try {
            val mappedByteBuffer = FileUtil.loadMappedFile(this, "model_16K_LR.tflite")
            val options = Interpreter.Options().apply {
                setNumThreads(2)
            }
            interpreter = Interpreter(mappedByteBuffer, options)

            val inTensor = interpreter!!.getInputTensor(0)
            val outTensor = interpreter!!.getOutputTensor(0)
            imageInputBuffer = TensorBuffer.createFixedSize(inTensor.shape(), inTensor.dataType())
            outputTensorBuffer = TensorBuffer.createFixedSize(outTensor.shape(), outTensor.dataType())

            axisLabels = FileUtil.loadLabels(this, "labels.txt")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to init TFLite", e)
        }
    }

    override fun onBind(intent: Intent): IBinder {
        Log.d(TAG, "Binding service")
        return serviceBinder
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        Log.d(TAG, "Starting service")

        intent?.extras?.let { bundle ->
            probabilityThreshold = bundle.getFloat("probabilityThreshold", probabilityThreshold)
            windowSize = bundle.getInt("windowSize", windowSize)
            topK = bundle.getInt("topK", topK)
        }

        if (windowSize < 1) windowSize = 1
        if (windowSize > SAMPLE_RATE) windowSize = SAMPLE_RATE

        Log.d(TAG, "Energy threshold: $energyThreshold")
        Log.d(TAG, "Probability threshold: $probabilityThreshold")
        Log.d(TAG, "Window size (hop): $windowSize")

        startRecording()
        return START_STICKY
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.channel_name),
            NotificationManager.IMPORTANCE_HIGH
        )
        channel.description = getString(R.string.channel_desc)
        channel.enableLights(true)
        channel.lightColor = Color.BLUE
        channel.enableVibration(true)
        val notificationManager = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        notificationManager.createNotificationChannel(channel)
    }

    private fun createNotification(): Notification {
        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(getString(R.string.notification_title))
            .setContentText(getString(R.string.notification_text))
            .setSmallIcon(R.drawable.baseline_notifications_24)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setAutoCancel(false)

        val resultIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val resultPendingIntent = PendingIntent.getActivity(
            this,
            0,
            resultIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        builder.setContentIntent(resultPendingIntent)

        notificationBuilder = builder
        return builder.build()
    }

    private fun queueDetection(word: String, confidence: Float) {
        val line = """{"timestamp":${System.currentTimeMillis()},"word":"$word","confidence":$confidence}"""
        openFileOutput(LOCAL_LOG_FILE, MODE_APPEND).use { out ->
            out.write((line + "\n").toByteArray())
        }
    }

    private fun uploadQueuedIfDue() {

        val prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        val last = prefs.getLong(KEY_LAST_UPLOAD_MS, 0L)
        val now = System.currentTimeMillis()
        if (now - last < UPLOAD_INTERVAL_MS) return

        val file = java.io.File(filesDir, LOCAL_LOG_FILE)
        if(!file.exists() || file.length() == 0L)
        {
            prefs.edit().putLong(KEY_LAST_UPLOAD_MS, now).apply()
            return
        }

        val lines = file.readLines().filter { it.isNotBlank() }
        if(lines.isEmpty())
        {
            prefs.edit().putLong(KEY_LAST_UPLOAD_MS, now).apply()
            return
        }

        val ref = detectionsRef ?: return
        val payload = mapOf(
            "uploadedAt" to now,
            "items" to lines
        )

        ref.push().setValue(payload)
            .addOnSuccessListener{
                file.writeText("")
                prefs.edit().putLong(KEY_LAST_UPLOAD_MS, now).apply()
            }
            .addOnFailureListener { e ->
                Log.e(TAG, "Daily upload failed", e)
            }
    }



    private fun updateNotification(label: String) {
        if (isBackground) return
        val now = System.currentTimeMillis()
        if (now - lastNotifMs < NOTIF_COOLDOWN_MS) return
        lastNotifMs = now

        val nb = notificationBuilder ?: return
        nb.setContentText(getText(R.string.notification_prediction).toString() + " " + label)
        val notificationManager = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        notificationManager.notify(NOTIFICATION_ID, nb.build())
    }

    fun setCallback(callback: RecordingCallback) {
        this.callback = callback
    }

    private fun updateData(data: ArrayList<Result>) {
        Collections.sort(data) { o1, o2 -> o2.confidence.compareTo(o1.confidence) }
        if (data.size > topK) data.subList(topK, data.size).clear()
        callback?.onDataUpdated(data)
    }

    private fun startRecording() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            return
        }
        if (isRecording) return

        isRecording = true
        audioRecordingThread = Thread { recordLoop() }.apply { start() }
    }

    private fun recordLoop() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_AUDIO)

        val ar = audioRecord
        if (ar == null || ar.state != AudioRecord.STATE_INITIALIZED) {
            Log.e(TAG, "AudioRecord not initialized")
            isRecording = false
            return
        }

        ar.startRecording()
        Log.v(TAG, "Start recording")

        var firstLoop = true

        val audioBuffer = ShortArray(recordingBufferSize)
        val hop = windowSize
        val keep = SAMPLE_RATE - hop

        while (isRecording) {
            val startIndex: Int
            val neededSamples: Int

            if (firstLoop) {
                startIndex = 0
                neededSamples = SAMPLE_RATE
                firstLoop = false
            } else {
                if (keep > 0) {
                    System.arraycopy(recordingBuffer, hop, recordingBuffer, 0, keep)
                }
                startIndex = keep
                neededSamples = hop
            }

            var totalRead = 0
            var sumAbsShort = 0L

            while (totalRead < neededSamples && isRecording) {
                val remaining = neededSamples - totalRead
                val toRead = minOf(remaining, audioBuffer.size)

                val read = ar.read(audioBuffer, 0, toRead)
                if (read <= 0) continue

                for (i in 0 until read) {
                    val s = audioBuffer[i]
                    sumAbsShort += kotlin.math.abs(s.toInt()).toLong()
                    recordingBuffer[startIndex + totalRead + i] = s.toDouble() / Short.MAX_VALUE
                }
                totalRead += read
            }

            windowCount++

            val level = sumAbsShort.toDouble() / (neededSamples.toDouble() * Short.MAX_VALUE.toDouble())
            if (level >= energyThreshold) {
                gatePassCount++;
                computeWords(recordingBuffer)
            }
            val now = System.currentTimeMillis()
            if (now - lastStatsLogMs > 1000L) {
                lastStatsLogMs = now
                Log.d(TAG, "stats: windows=$windowCount gatePass=$gatePassCount infer=$inferCount thr=$energyThreshold")
            }
        }

        stopAudio()
    }

    private fun uploadDetection(word: String, confidence: Float) {
        val ref = detectionsRef ?: return
        val entry = mapOf(
            "timestamp" to System.currentTimeMillis(),
            "word" to word,
            "confidence" to confidence.toDouble()
        )
        ref.push()
            .setValue(entry)
            .addOnFailureListener { e -> Log.e(TAG, "Firebase upload failed", e) }
    }



    private fun computeWords(audio: DoubleArray) {
        val localInterpreter = interpreter ?: return
        val labels = axisLabels ?: return
        val inBuf = imageInputBuffer ?: return
        val outBuf = outputTensorBuffer ?: return

        val mfccInput: FloatArray = mfccConvert.process(audio)

        inBuf.loadArray(mfccInput, inBuf.shape)

        inferCount++;


        localInterpreter.run(inBuf.buffer, outBuf.buffer)

        val labelMap = TensorLabel(labels, probabilityProcessor.process(outBuf)).mapWithFloatValue

        val results = ArrayList<Result>(labelMap.size)
        var bestLabel: String? = null
        var bestVal = -1f

        for (e in labelMap.entries) {
            val v = e.value
            results.add(Result(e.key, v.toDouble()))
            if (v > bestVal) {
                bestVal = v
                bestLabel = e.key
            }
        }

        if (bestVal > probabilityThreshold && bestLabel != null) {
            queueDetection(bestLabel!!, bestVal)
            updateData(results)
            updateNotification(bestLabel!!)
        }
    }

    fun foreground() {
        val notif = createNotification()
        startForeground(NOTIFICATION_ID, notif)
        isBackground = false
    }

    fun background() {
        isBackground = true
        stopForeground(STOP_FOREGROUND_DETACH)
    }

    private fun stopAudio() {
        try {
            audioRecord?.stop()
        } catch (_: Exception) {}
    }

    private fun stopRecording() {
        isRecording = false
    }

    override fun onDestroy() {
        stopRecording()

        try {
            audioRecordingThread?.join(300)
        } catch (_: Exception) {}

        stopAudio()
        audioRecord?.release()
        audioRecord = null

        interpreter?.close()
        interpreter = null

        super.onDestroy()
        Log.d(TAG, "Destroying service")
    }
}
