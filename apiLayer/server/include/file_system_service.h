#pragma once
#include <filesystem>
#include <memory> 
#include <string>
#include <vector>
#include <crow/json.h>

class FileModel{
    public: 
        FileModel(std::string p, bool d, std::string e);
        crow::json::wvalue toJson() const;
    private:
        std::string path;
        bool isDir;
        std::string ext;
};

class DirReader{
    public:
        DirReader(std::string path);
        std::vector<FileModel> getAllDirs();
        std::vector<FileModel> getAllFiles();
    private:
        std::shared_ptr<std::filesystem::path> base_dir;
};

