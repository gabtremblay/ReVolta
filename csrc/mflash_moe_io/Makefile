CXX ?= g++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -fPIC
LDFLAGS := -shared
LDLIBS := -luring

TARGET := libmflash_moe_io.so

.PHONY: all clean
all: $(TARGET)

$(TARGET): mflash_moe_io.cpp mflash_moe_io.h
	$(CXX) $(CXXFLAGS) $(LDFLAGS) mflash_moe_io.cpp $(LDLIBS) -o $(TARGET)

clean:
	rm -f $(TARGET)
