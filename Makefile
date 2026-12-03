CXX := mpic++
CXXFLAGS_EXTRA := -DUSE_MPI

BUILD_DIR := build
TARGET    := program

CXXFLAGS := -std=c++20 -Wall -O2 -Iinclude $(CXXFLAGS_EXTRA)
CPPFLAGS := -MMD -MP
LDLIBS   := -lGL -ldl -lpthread -lX11 -lglfw

SRCS := $(wildcard src/*.cpp src/*.c)
OBJS := $(SRCS:src/%.cpp=$(BUILD_DIR)/%.o)
OBJS := $(OBJS:src/%.c=$(BUILD_DIR)/%.o)
DEPS := $(OBJS:.o=.d)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	$(RM) -r $(BUILD_DIR) $(TARGET)

-include $(DEPS)

.PHONY: all clean
