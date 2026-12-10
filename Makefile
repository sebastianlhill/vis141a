CXX := mpic++
CXXFLAGS_EXTRA := -DUSE_MPI

BUILD_DIR := build
TARGET    := program

IMGUI_DIR := imgui

CXXFLAGS := -std=c++20 -Wall -O2 -Iinclude -I$(IMGUI_DIR) -I$(IMGUI_DIR)/backends $(CXXFLAGS_EXTRA)
CPPFLAGS := -MMD -MP
LDLIBS   := -lGL -ldl -lpthread -lX11 -lglfw

SRCS := $(wildcard src/*.cpp src/*.c)
OBJS := $(SRCS:src/%.cpp=$(BUILD_DIR)/%.o)
OBJS := $(OBJS:src/%.c=$(BUILD_DIR)/%.o)

IMGUI_SRCS := \
	$(IMGUI_DIR)/imgui.cpp \
	$(IMGUI_DIR)/imgui_draw.cpp \
	$(IMGUI_DIR)/imgui_tables.cpp \
	$(IMGUI_DIR)/imgui_widgets.cpp \
	$(IMGUI_DIR)/imgui_demo.cpp \
	$(IMGUI_DIR)/backends/imgui_impl_glfw.cpp \
	$(IMGUI_DIR)/backends/imgui_impl_opengl3.cpp
IMGUI_OBJS := $(IMGUI_SRCS:%.cpp=$(BUILD_DIR)/%.o)
OBJS += $(IMGUI_OBJS)
DEPS := $(OBJS:.o=.d)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	$(RM) -r $(BUILD_DIR) $(TARGET)

-include $(DEPS)

.PHONY: all clean
