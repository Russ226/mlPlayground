#include <crow/json.h>
#include "file_system_service.h"

FileModel::FileModel(std::string p, bool d, std::string e)
{
    path = p;
    isDir = d;
    ext = e;
}

crow::json::wvalue FileModel::toJson() const
{
    crow::json::wvalue f;
    f["path"] = path;
    f["isDir"] = isDir;
    f["ext"] = ext;
    return f;
}

DirReader::DirReader(std::string path)
{
    // check if dir exists
    base_dir = std::make_shared<std::filesystem::path>(std::move(path));
}

std::vector<FileModel> DirReader::getAllDirs()
{
    std::vector<FileModel> dir_list;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(*base_dir))
    {
        if (entry.is_directory())
        {
            dir_list.push_back(FileModel(entry.path().string(), true, ""));
        }
    }

    return dir_list;
}

std::vector<FileModel> DirReader::getAllFiles()
{
    std::vector<FileModel> file_list;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(*base_dir))
    {
        if (entry.is_regular_file())
        {
            file_list.push_back(FileModel(entry.path().string(), false, entry.path().extension().string()));
        }
    }

    return file_list;
}