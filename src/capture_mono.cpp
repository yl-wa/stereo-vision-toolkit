#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <sstream>

namespace fs = std::filesystem;

static std::string now_ms_string() {
    using namespace std::chrono;
    auto ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
    return std::to_string(ms);
}

int main(int argc, char** argv) {
    int cam_id = 0;
    std::string out_dir = "data/mono";
    int width = 1280, height = 720;

    // 用法：
    // capture_mono.exe [cam_id] [out_dir] [width] [height]
    if (argc >= 2) cam_id = std::stoi(argv[1]);
    if (argc >= 3) out_dir = argv[2];
    if (argc >= 4) width = std::stoi(argv[3]);
    if (argc >= 5) height = std::stoi(argv[4]);

    fs::create_directories(out_dir);

    cv::VideoCapture cap(cam_id, cv::CAP_ANY);
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Failed to open camera: " << cam_id << "\n";
        std::cerr << "Try cam_id=0/1/2 ...\n";
        return 1;
    }

    cap.set(cv::CAP_PROP_FRAME_WIDTH, width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, height);

    // 实际拿到的分辨率（有些相机会自动改）
    int real_w = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int real_h = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);

    std::cout << "Capture Mono\n"
        << "Keys: [s]=save, [q]=quit\n"
        << "cam_id=" << cam_id
        << ", out_dir=" << out_dir
        << ", request=" << width << "x" << height
        << ", actual=" << real_w << "x" << real_h << "\n";

    int idx = 1;
    cv::Mat frame;

    while (true) {
        cap >> frame;
        if (frame.empty()) continue;

        // 左上角叠字：时间戳 + 帧序号
        std::string t = now_ms_string();
        std::ostringstream overlay;
        overlay << "cam" << cam_id << "  idx=" << idx << "  t=" << t;
        cv::putText(frame, overlay.str(), { 20, 40 },
            cv::FONT_HERSHEY_SIMPLEX, 0.9, { 0, 255, 0 }, 2);

        cv::imshow("capture_mono", frame);
        char key = (char)cv::waitKey(1);

        if (key == 'q' || key == 27) break;

        if (key == 's') {
            std::ostringstream name;
            name << out_dir << "/cam" << cam_id << "_"
                << std::setw(4) << std::setfill('0') << idx
                << "_" << t << ".png";

            if (cv::imwrite(name.str(), frame)) {
                std::cout << "[OK] Saved: " << name.str() << "\n";
                idx++;
            }
            else {
                std::cerr << "[ERROR] Failed to save image.\n";
            }
        }
    }

    return 0;
}