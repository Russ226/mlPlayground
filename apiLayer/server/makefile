
CXX := g++
CXXFLAGS := -std=c++20 -Iinclude -Icrow -O2

SERV_PATH := ./src/services
SERV_SRCS := $(wildcard $(SERV_PATH)/*.cpp)
SERV_OBJS := $(patsubst %.cpp,%.o,$(SERV_SRCS))

all: scratch

$(SERV_PATH)/%.o: $(SERV_PATH)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

libservices.a: $(SERV_OBJS)
	ar rcs $@ $^

scratch: scratch.cpp libservices.a
	$(CXX) $(CXXFLAGS) $< -L. -lservices -o scratch.exe -lm

clean:
	rm -f $(SERV_PATH)/*.o libservices.a scratch.exe