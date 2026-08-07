CXX := g++
CXXFLAGS := -std=c++20 -Iinclude -Icrow -O2

OUT_DIR := out
SERV_PATH := ./src/services
SERV_SRCS := $(wildcard $(SERV_PATH)/*.cpp)
SERV_OBJS := $(patsubst $(SERV_PATH)/%.cpp,$(OUT_DIR)/%.o,$(SERV_SRCS))

all: $(OUT_DIR)/scratch.exe

$(OUT_DIR):
	mkdir -p $@

$(OUT_DIR)/%.o: $(SERV_PATH)/%.cpp | $(OUT_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OUT_DIR)/libservices.a: $(SERV_OBJS) | $(OUT_DIR)
	ar rcs $@ $^

$(OUT_DIR)/scratch.exe: src/scratch.cpp $(OUT_DIR)/libservices.a | $(OUT_DIR)
	$(CXX) $(CXXFLAGS) $< -L$(OUT_DIR) -lservices -o $@ -lm

clean:
	rm -f $(OUT_DIR)/*.o $(OUT_DIR)/libservices.a $(OUT_DIR)/scratch.exe
