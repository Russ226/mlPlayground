#include <iostream>
#include <string>
#include "file_system_service.h"

int main(){
    std::string base_path = "/home/russ/Desktop/mlPlayground/logs";

    DirReader reader = DirReader(base_path);

    auto all_dirs = reader.getAllDirs();

    for(const auto& dir: all_dirs){
        std::cout << dir.toJson().dump() << std::endl;
    }

}