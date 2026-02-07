#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <iomanip>
#include <cmath>
#include <chrono>
#include <sstream>

using namespace cv;
using namespace std;

struct ImgErr {
    string path;
    double rmse;
    int npts;
};

static double perImageRMSE(const vector<Point3f>& obj,
    const vector<Point2f>& img,
    const Mat& K, const Mat& D,
    const Mat& rvec, const Mat& tvec) {
    vector<Point2f> proj;
    projectPoints(obj, rvec, tvec, K, D, proj);

    double sse = 0.0;
    for (int i = 0; i < (int)img.size(); i++) {
        Point2f d = proj[i] - img[i];
        sse += d.dot(d);
    }
    double denom = (double)std::max(1, (int)img.size());
    return std::sqrt(sse / denom);
}

static int parseIntFlag(int argc, char** argv, const string& key, int defaultVal) {
    // key example: "--preview="
    for (int i = 1; i < argc; ++i) {
        string s = argv[i];
        if (s.rfind(key, 0) == 0) {
            return stoi(s.substr(key.size()));
        }
    }
    return defaultVal;
}

static string parseStrFlag(int argc, char** argv, const string& key, const string& defaultVal) {
    // key example: "--out="
    for (int i = 1; i < argc; ++i) {
        string s = argv[i];
        if (s.rfind(key, 0) == 0) {
            return s.substr(key.size());
        }
    }
    return defaultVal;
}

static string nowTimestamp() {
    using namespace std::chrono;
    auto t = system_clock::now();
    time_t tt = system_clock::to_time_t(t);
    tm local_tm{};
#ifdef _WIN32
    localtime_s(&local_tm, &tt);
#else
    local_tm = *std::localtime(&tt);
#endif
    std::ostringstream os;
    os << std::put_time(&local_tm, "%Y%m%d_%H%M%S");
    return os.str();
}

int main(int argc, char** argv) {
    cout << "=== calib_mono (args version) ===\n";
    cout << "Usage:\n"
        << "  calib_mono.exe <imgDir> <cols> <rows> <square_mm> [--preview=5] [--out=xxx.yaml]\n\n";

    // ===== 默认值（不传参数也能跑）=====
    string imgDir = "E:/My Code/stereo-vision-toolkit/data/mono";
    int cols = 11, rows = 8;          // 内角点数量（不是格子数）
    float squareSize = 6.0f;          // 单位：mm
    int previewN = parseIntFlag(argc, argv, "--preview=", 0);
    string outPath = parseStrFlag(argc, argv, "--out=", ""); // 空则自动命名
    // ==================================

    // 位置参数：imgDir cols rows square_mm
    if (argc >= 2) imgDir = argv[1];
    if (argc >= 3) cols = stoi(argv[2]);
    if (argc >= 4) rows = stoi(argv[3]);
    if (argc >= 5) squareSize = (float)stof(argv[4]);

    Size boardSize(cols, rows);

    cout << "imgDir = " << imgDir << "\n";
    cout << "board  = " << cols << " x " << rows << " (inner corners)\n";
    cout << "square = " << squareSize << " mm\n";
    cout << "preview= " << previewN << "\n";

    // 1) 生成棋盘三维点（单位：mm）
    vector<Point3f> objp;
    objp.reserve(boardSize.width * boardSize.height);
    for (int i = 0; i < boardSize.height; i++) {
        for (int j = 0; j < boardSize.width; j++) {
            objp.push_back(Point3f(j * squareSize, i * squareSize, 0));
        }
    }

    vector<vector<Point3f>> objPoints;
    vector<vector<Point2f>> imgPoints;
    vector<string> usedFiles;

    // 2) 找到所有图片（png/jpg/jpeg）
    vector<String> images, images2, images3;
    glob(imgDir + "/*.png", images);
    glob(imgDir + "/*.jpg", images2);
    glob(imgDir + "/*.jpeg", images3);
    images.insert(images.end(), images2.begin(), images2.end());
    images.insert(images.end(), images3.begin(), images3.end());
    sort(images.begin(), images.end());

    cout << "Found " << images.size() << " images.\n";
    if (images.empty()) {
        cout << "[ERROR] No images found in: " << imgDir << "\n";
        return -1;
    }

    Mat frame, gray;
    Size imageSize;
    int successImages = 0;

    for (size_t i = 0; i < images.size(); i++) {
        frame = imread(images[i]);
        if (frame.empty()) continue;

        imageSize = frame.size();
        cvtColor(frame, gray, COLOR_BGR2GRAY);

        vector<Point2f> corners;
        bool found = findChessboardCorners(
            gray, boardSize, corners,
            CALIB_CB_ADAPTIVE_THRESH | CALIB_CB_NORMALIZE_IMAGE
        );

        if (!found) {
            cout << "Failed corners: " << images[i] << "\n";
            continue;
        }

        cornerSubPix(gray, corners, Size(11, 11), Size(-1, -1),
            TermCriteria(TermCriteria::EPS + TermCriteria::COUNT, 30, 0.1));

        imgPoints.push_back(corners);
        objPoints.push_back(objp);
        usedFiles.push_back((string)images[i]);
        successImages++;

        // 只预览前 N 张“成功检测到角点”的图片
        if (previewN > 0 && successImages <= previewN) {
            drawChessboardCorners(frame, boardSize, corners, found);
            imshow("Calibration Preview", frame);
            waitKey(120);
        }
    }

    if (previewN > 0) destroyAllWindows();

    if (successImages < 8) {
        cout << "[ERROR] Not enough valid images! Need at least 8, got " << successImages << "\n";
        return -1;
    }

    cout << "\nStart Calibrating...\n";

    Mat cameraMatrix, distCoeffs;
    vector<Mat> rvecs, tvecs;

    double rms = calibrateCamera(objPoints, imgPoints, imageSize,
        cameraMatrix, distCoeffs, rvecs, tvecs);

    cout << "Calibration Done!\n";
    cout << "RMS (OpenCV): " << rms << "\n";
    cout << "\nK:\n" << cameraMatrix << "\n";
    cout << "\nD:\n" << distCoeffs << "\n";

    // 3) 每张图重投影误差排行
    vector<ImgErr> errs;
    errs.reserve(imgPoints.size());
    for (int i = 0; i < (int)imgPoints.size(); i++) {
        double e = perImageRMSE(objp, imgPoints[i], cameraMatrix, distCoeffs, rvecs[i], tvecs[i]);
        errs.push_back({ usedFiles[i], e, (int)imgPoints[i].size() });
    }
    sort(errs.begin(), errs.end(), [](const ImgErr& a, const ImgErr& b) {
        return a.rmse > b.rmse; // worst -> best
        });

    cout << "\n=== Per-image RMSE (worst -> best) ===\n";
    for (int i = 0; i < (int)errs.size(); i++) {
        cout << setw(2) << (i + 1)
            << "  rmse=" << fixed << setprecision(4) << errs[i].rmse
            << "  pts=" << errs[i].npts
            << "  " << errs[i].path << "\n";
    }

    // 4) 保存结果文件（默认不覆盖）
    if (outPath.empty()) {
        outPath = imgDir + "/calib_result_" + nowTimestamp() + ".yaml";
    }

    FileStorage fs(outPath, FileStorage::WRITE);
    fs << "image_width" << imageSize.width;
    fs << "image_height" << imageSize.height;
    fs << "board_inner_cols" << boardSize.width;
    fs << "board_inner_rows" << boardSize.height;
    fs << "square_size_mm" << squareSize;  // ✅ 单位：mm
    fs << "K" << cameraMatrix;
    fs << "D" << distCoeffs;
    fs << "rms" << rms;
    fs.release();

    cout << "\n[OK] Saved: " << outPath << "\n";
    return 0;
}