#include "../../include/service/r_peaks_detection_service.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <limits>
#include <QImage>
#include <QPainter>
#include <QPen>
#include <QColor>

static void ExportRPeaksCsv(const std::vector<RPeaksAnnotatedSignalDatapoint>& data, const std::string& path, std::size_t mainChannel) {
    std::ofstream out(path);
    if (!out.is_open()) return;
    out << "index,time,amplitude,peak\n";
    for (std::size_t i = 0; i < data.size(); ++i) {
        double t = static_cast<double>(i);
        double amp = data[i].channelValues.empty() ? 0.0 : data[i].channelValues[mainChannel];
        out << i << "," << t << "," << amp << "," << (data[i].peak ? 1 : 0) << "\n";
    }
}

static void ExportRPeaksJson(const std::vector<RPeaksAnnotatedSignalDatapoint>& data, const std::string& path, std::size_t mainChannel) {
    std::ofstream out(path);
    if (!out.is_open()) return;
    out << "[\n";
    for (std::size_t i = 0; i < data.size(); ++i) {
        double t = static_cast<double>(i);
        double amp = data[i].channelValues.empty() ? 0.0 : data[i].channelValues[mainChannel];
        out << "  {\"index\":" << i << ",\"time\":" << t << ",\"amplitude\":" << amp << ",\"peak\":" << (data[i].peak ? "true" : "false") << "}";
        if (i + 1 != data.size()) out << ",";
        out << "\n";
    }
    out << "]\n";
}

static void SaveRPeaksPng(const std::vector<RPeaksAnnotatedSignalDatapoint>& data, const std::string& path, std::size_t mainChannel) {
    if (data.empty() || data[0].channelValues.empty()) return;
    const int width = 1200;
    const int height = 400;
    QImage image(width, height, QImage::Format_ARGB32);
    image.fill(Qt::white);
    double minVal = std::numeric_limits<double>::max();
    double maxVal = std::numeric_limits<double>::lowest();
    for (const auto& d : data) {
        double v = d.channelValues[mainChannel];
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
    }
    if (maxVal - minVal < 1e-9) {
        maxVal = minVal + 1.0;
    }
    QPainter p(&image);
    QPen penSignal(Qt::black);
    penSignal.setWidth(1);
    p.setPen(penSignal);
    const int n = static_cast<int>(data.size());
    for (int i = 1; i < n; ++i) {
        double v1 = data[i - 1].channelValues[mainChannel];
        double v2 = data[i].channelValues[mainChannel];
        int x1 = static_cast<int>((i - 1) * (width - 1) / std::max(1, n - 1));
        int x2 = static_cast<int>(i * (width - 1) / std::max(1, n - 1));
        int y1 = height - 1 - static_cast<int>((v1 - minVal) / (maxVal - minVal) * (height - 1));
        int y2 = height - 1 - static_cast<int>((v2 - minVal) / (maxVal - minVal) * (height - 1));
        p.drawLine(x1, y1, x2, y2);
    }
    QPen penPeak(Qt::red);
    penPeak.setWidth(3);
    p.setPen(penPeak);
    for (int i = 0; i < n; ++i) {
        if (!data[i].peak) continue;
        double v = data[i].channelValues[mainChannel];
        int x = static_cast<int>(i * (width - 1) / std::max(1, n - 1));
        int y = height - 1 - static_cast<int>((v - minVal) / (maxVal - minVal) * (height - 1));
        p.drawEllipse(QPoint(x, y), 4, 4);
    }
    p.end();
    image.save(QString::fromStdString(path), "PNG");
}

std::vector<RPeaksAnnotatedSignalDatapoint> RPeaksDetectionService::Detect(
    const std::vector<SignalDatapoint> &datapoints, int frequency) {

    std::vector<RPeaksAnnotatedSignalDatapoint> result;
    result.resize(datapoints.size());

    if (datapoints.empty())
        return result;

    if (frequency <= 0)
        frequency = 360;

    const size_t N = datapoints.size();
    const size_t numChannels = datapoints[0].channelValues.size();
    if (numChannels == 0)
        return result;

    const size_t mainChannel = 0;

    for (size_t i = 0; i < N; ++i) {
        static_cast<SignalDatapoint&>(result[i]) = datapoints[i];
        result[i].peak = false;
    }

    std::vector<double> ecg(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        ecg[i] = static_cast<double>(datapoints[i].channelValues[mainChannel]);
    }

    std::vector<double> der(N, 0.0);
    for (size_t n = 2; n + 2 < N; ++n) {
        der[n] = (-ecg[n - 2] - 2.0 * ecg[n - 1] + 2.0 * ecg[n + 1] + ecg[n + 2]) / 8.0;
    }

    std::vector<double> squared(N, 0.0);
    for (size_t n = 0; n < N; ++n) {
        squared[n] = der[n] * der[n];
    }

    int windowSize = static_cast<int>(0.15 * frequency);
    if (windowSize < 1) windowSize = 1;
    if (windowSize > static_cast<int>(N)) windowSize = static_cast<int>(N);

    std::vector<double> integrated(N, 0.0);
    double sum = 0.0;

    for (int n = 0; n < static_cast<int>(N); ++n) {
        sum += squared[n];
        if (n >= windowSize)
            sum -= squared[n - windowSize];

        if (n >= windowSize - 1)
            integrated[n] = sum / windowSize;
        else
            integrated[n] = 0.0;
    }

    double meanIntegrated = 0.0;
    for (size_t n = 0; n < N; ++n)
        meanIntegrated += integrated[n];
    meanIntegrated /= static_cast<double>(N);

    double threshold = 1.5 * meanIntegrated;

    int refractorySamples = static_cast<int>(0.25 * frequency);
    int lastPeakIndex = -refractorySamples * 2;

    for (int n = 1; n + 1 < static_cast<int>(N); ++n) {
        bool isLocalMax = integrated[n] > integrated[n - 1] && integrated[n] >= integrated[n + 1];
        bool aboveThreshold = integrated[n] > threshold;
        bool refractoryOk = (n - lastPeakIndex) > refractorySamples;

        if (isLocalMax && aboveThreshold && refractoryOk) {
            int searchRadius = static_cast<int>(0.05 * frequency);
            if (searchRadius < 1) searchRadius = 1;

            int start = std::max(0, n - searchRadius);
            int end   = std::min(static_cast<int>(N) - 1, n + searchRadius);

            int bestIndex = n;
            double bestValue = ecg[n];
            for (int k = start; k <= end; ++k) {
                if (ecg[k] > bestValue) {
                    bestValue = ecg[k];
                    bestIndex = k;
                }
            }

            result[bestIndex].peak = true;
            lastPeakIndex = bestIndex;
        }
    }

    ExportRPeaksCsv(result, "r_peaks.csv", mainChannel);
    ExportRPeaksJson(result, "r_peaks.json", mainChannel);
    SaveRPeaksPng(result, "r_peaks.png", mainChannel);

    return result;
}
