CXX := mpic++

CXXFLAGS := -std=c++20 -Wall -O2 \
	-I../include -I../imgui -I../imgui/backends

LDLIBS := -lGL -ldl -lpthread -lX11 -lglfw

BUILD_DIR := build
TARGET    := mpi_imgui_test

IMGUI_SRCS := \
	../imgui/imgui.cpp \
	../imgui/imgui_draw.cpp \
	../imgui/imgui_tables.cpp \
	../imgui/imgui_widgets.cpp \
	../imgui/imgui_demo.cpp \
	../imgui/backends/imgui_impl_glfw.cpp \
	../imgui/backends/imgui_impl_opengl3.cpp

IMGUI_OBJS := $(patsubst ../imgui/%.cpp,$(BUILD_DIR)/%.o,$(IMGUI_SRCS))
OBJS := $(BUILD_DIR)/main.o $(BUILD_DIR)/glad.o $(IMGUI_OBJS)
DEPS := $(OBJS:.o=.d)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)
	@mkdir -p $(dir $@)
	$(CXX) -MMD -MP $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: ../imgui/%.cpp | $(BUILD_DIR)
	@mkdir -p $(dir $@)
	$(CXX) -MMD -MP $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/glad.o: ../src/glad.c | $(BUILD_DIR)
	$(CXX) -MMD -MP $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	$(RM) -r $(BUILD_DIR) $(TARGET)

-include $(DEPS)

.PHONY: all clean
