cmake_minimum_required(VERSION 3.16)

project(SwisTrack VERSION 4.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SWISTRACK_BUILD_GUI "Build the SwisTrack GUI application" ON)
option(SWISTRACK_BUILD_BATCH "Build the SwisTrack-batch command line tool" ON)
option(SWISTRACK_WITH_SQLITE3 "Build the SQLite3 output component" OFF)
option(SWISTRACK_BUILD_TESTS "Build the unit tests" ON)

# OpenCV 5 moved the contour geometry functions into the geometry module.
# Marker detection uses objdetect (OpenCV >= 4.7) or the contrib aruco module (older versions).
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui video
	OPTIONAL_COMPONENTS geometry calib3d objdetect aruco dnn)
# Marker detection (MarkerDetector.cpp): objdetect on OpenCV >= 4.7, the contrib aruco module before
set(SWISTRACK_OPENCV_DEFINITIONS)
if(OpenCV_objdetect_FOUND)
	list(APPEND SWISTRACK_OPENCV_DEFINITIONS SWISTRACK_HAVE_OPENCV_OBJDETECT)
endif()
if(OpenCV_aruco_FOUND)
	list(APPEND SWISTRACK_OPENCV_DEFINITIONS SWISTRACK_HAVE_ARUCO_CONTRIB)
endif()

set(SWISTRACK_WX_COMPONENTS xml base)
if(SWISTRACK_BUILD_GUI)
	set(SWISTRACK_WX_COMPONENTS adv net core xml base)
endif()
find_package(wxWidgets 3.0 REQUIRED COMPONENTS ${SWISTRACK_WX_COMPONENTS})
include(${wxWidgets_USE_FILE})

if(MSVC)
	add_compile_definitions(_CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES NOMINMAX)
	add_compile_options(/MP /utf-8)
endif()

# --- libtsai (camera calibration, C) ---------------------------------------
file(GLOB LIBTSAI_SOURCES CONFIGURE_DEPENDS
	3rdParty/libtsai/tsaisrc/*.c
	3rdParty/libtsai/mathsrc/*.c
	3rdParty/libtsai/mathsrc/minpack/*.c
	3rdParty/libtsai/include/*.c)
add_library(tsai STATIC ${LIBTSAI_SOURCES})
# f2c-generated K&R C: not valid in C23, which newer compilers use by default
set_target_properties(tsai PROPERTIES C_STANDARD 99 C_EXTENSIONS ON)
target_include_directories(tsai
	PUBLIC 3rdParty/libtsai/include
	PRIVATE 3rdParty/libtsai/tsaisrc 3rdParty/libtsai/mathsrc 3rdParty/libtsai/mathsrc/minpack)
if(NOT MSVC)
	target_compile_options(tsai PRIVATE -w)
	target_link_libraries(tsai PUBLIC m)
endif()

# --- SwisTrack core ---------------------------------------------------------
file(GLOB SWISTRACK_CORE_SOURCES CONFIGURE_DEPENDS Code/core/*.cpp)
add_library(SwisTrackCore STATIC ${SWISTRACK_CORE_SOURCES})
target_include_directories(SwisTrackCore PUBLIC Code/core)
target_include_directories(SwisTrackCore SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(SwisTrackCore PUBLIC tsai ${OpenCV_LIBS} ${wxWidgets_LIBRARIES})
target_compile_definitions(SwisTrackCore PUBLIC ${SWISTRACK_OPENCV_DEFINITIONS})
# Deep learning detectors need OpenCV's dnn module (otherwise the component is built as a stub that reports an error)
if(OpenCV_dnn_FOUND)
	target_compile_definitions(SwisTrackCore PUBLIC SWISTRACK_OPENCV_DNN=1)
else()
	target_compile_definitions(SwisTrackCore PUBLIC SWISTRACK_OPENCV_DNN=0)
	message(STATUS "OpenCV dnn module not found: ObjectDetectionDNN will be disabled")
endif()
if(SWISTRACK_WITH_SQLITE3)
	find_package(SQLite3 REQUIRED)
	target_compile_definitions(SwisTrackCore PUBLIC USE_SQLITE3)
	target_link_libraries(SwisTrackCore PUBLIC SQLite::SQLite3)
endif()

# Files the application needs at runtime (component descriptions, default config)
set(SWISTRACK_RUNTIME_DIR ${CMAKE_CURRENT_SOURCE_DIR}/SwisTrackEnvironment)

# --- GUI --------------------------------------------------------------------
if(SWISTRACK_BUILD_GUI)
	file(GLOB SWISTRACK_GUI_SOURCES CONFIGURE_DEPENDS Code/gui/*.cpp)
	if(WIN32)
		list(APPEND SWISTRACK_GUI_SOURCES Code/gui/MSVisualStudio/SwisTrack-GUI.rc)
	endif()

	if(APPLE)
		add_executable(SwisTrack MACOSX_BUNDLE ${SWISTRACK_GUI_SOURCES})
		set_target_properties(SwisTrack PROPERTIES
			MACOSX_BUNDLE_BUNDLE_NAME SwisTrack
			MACOSX_BUNDLE_GUI_IDENTIFIER org.swistrack.SwisTrack
			MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION}
			MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION})
		# Ship component descriptions inside SwisTrack.app/Contents/Resources
		add_custom_command(TARGET SwisTrack POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_directory
				${SWISTRACK_RUNTIME_DIR}/Components
				$<TARGET_BUNDLE_CONTENT_DIR:SwisTrack>/Resources/Components
			COMMAND ${CMAKE_COMMAND} -E copy
				${SWISTRACK_RUNTIME_DIR}/default.swistrack
				$<TARGET_BUNDLE_CONTENT_DIR:SwisTrack>/Resources/default.swistrack)
	else()
		add_executable(SwisTrack WIN32 ${SWISTRACK_GUI_SOURCES})
	endif()
	target_include_directories(SwisTrack PRIVATE Code/gui)
	target_link_libraries(SwisTrack PRIVATE SwisTrackCore)
endif()

# --- Batch ------------------------------------------------------------------
if(SWISTRACK_BUILD_BATCH)
	file(GLOB SWISTRACK_BATCH_SOURCES CONFIGURE_DEPENDS Code/batch/*.cpp)
	add_executable(SwisTrack-batch ${SWISTRACK_BATCH_SOURCES})
	target_link_libraries(SwisTrack-batch PRIVATE SwisTrackCore)
endif()

# --- Copy runtime files next to the executables (build tree) -----------------
function(swistrack_copy_runtime_files target)
	add_custom_command(TARGET ${target} POST_BUILD
		COMMAND ${CMAKE_COMMAND} -E copy_directory
			${SWISTRACK_RUNTIME_DIR}/Components $<TARGET_FILE_DIR:${target}>/Components
		COMMAND ${CMAKE_COMMAND} -E copy
			${SWISTRACK_RUNTIME_DIR}/default.swistrack $<TARGET_FILE_DIR:${target}>/default.swistrack)
endfunction()
if(SWISTRACK_BUILD_GUI AND NOT APPLE)
	swistrack_copy_runtime_files(SwisTrack)
endif()
if(SWISTRACK_BUILD_BATCH)
	swistrack_copy_runtime_files(SwisTrack-batch)
endif()

# --- Tests ------------------------------------------------------------------
if(SWISTRACK_BUILD_TESTS)
	enable_testing()
	add_executable(TestLinearAssignment Code/tests/TestLinearAssignment.cpp Code/core/LinearAssignment.cpp)
	target_include_directories(TestLinearAssignment PRIVATE Code/core)
	add_test(NAME LinearAssignment COMMAND TestLinearAssignment)
	add_executable(TestMultiObjectTracker Code/tests/TestMultiObjectTracker.cpp Code/core/MultiObjectTracker.cpp Code/core/LinearAssignment.cpp)
	target_include_directories(TestMultiObjectTracker PRIVATE Code/core)
	target_include_directories(TestMultiObjectTracker SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(TestMultiObjectTracker PRIVATE opencv_core)
	add_test(NAME MultiObjectTracker COMMAND TestMultiObjectTracker)
	add_executable(TestCameraMotionEstimator Code/tests/TestCameraMotionEstimator.cpp Code/core/CameraMotionEstimator.cpp Code/core/MultiObjectTracker.cpp Code/core/LinearAssignment.cpp)
	target_include_directories(TestCameraMotionEstimator PRIVATE Code/core)
	target_include_directories(TestCameraMotionEstimator SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(TestCameraMotionEstimator PRIVATE opencv_core opencv_imgproc opencv_video)
	add_test(NAME CameraMotionEstimator COMMAND TestCameraMotionEstimator)
	add_executable(TestBlobSplitter Code/tests/TestBlobSplitter.cpp Code/core/BlobSplitter.cpp)
	target_include_directories(TestBlobSplitter PRIVATE Code/core)
	target_include_directories(TestBlobSplitter SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(TestBlobSplitter PRIVATE opencv_core opencv_imgproc)
	add_test(NAME BlobSplitter COMMAND TestBlobSplitter)
	add_executable(TestIdentityRecovery Code/tests/TestIdentityRecovery.cpp Code/core/IdentityRecovery.cpp Code/core/LinearAssignment.cpp)
	target_include_directories(TestIdentityRecovery PRIVATE Code/core)
	target_include_directories(TestIdentityRecovery SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(TestIdentityRecovery PRIVATE opencv_core)
	add_test(NAME IdentityRecovery COMMAND TestIdentityRecovery)
	add_executable(TestIdentityClassifier Code/tests/TestIdentityClassifier.cpp Code/core/IdentityClassifier.cpp)
	target_include_directories(TestIdentityClassifier PRIVATE Code/core)
	target_include_directories(TestIdentityClassifier SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_compile_definitions(TestIdentityClassifier PRIVATE ${SWISTRACK_OPENCV_DEFINITIONS} SWISTRACK_OPENCV_DNN=$<BOOL:${OpenCV_dnn_FOUND}>)
	target_link_libraries(TestIdentityClassifier PRIVATE ${OpenCV_LIBS})
	add_test(NAME IdentityClassifier COMMAND TestIdentityClassifier)

	add_executable(TestMarkerDetector Code/tests/TestMarkerDetector.cpp Code/core/MarkerDetector.cpp)
	target_include_directories(TestMarkerDetector PRIVATE Code/core)
	target_include_directories(TestMarkerDetector SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_compile_definitions(TestMarkerDetector PRIVATE ${SWISTRACK_OPENCV_DEFINITIONS})
	target_link_libraries(TestMarkerDetector PRIVATE ${OpenCV_LIBS})
	add_test(NAME MarkerDetector COMMAND TestMarkerDetector)
	if(OpenCV_dnn_FOUND)
		add_executable(TestObjectDetectorDNN Code/tests/TestObjectDetectorDNN.cpp Code/core/ObjectDetectorDNN.cpp)
		target_include_directories(TestObjectDetectorDNN PRIVATE Code/core)
		target_include_directories(TestObjectDetectorDNN SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
		target_compile_definitions(TestObjectDetectorDNN PRIVATE SWISTRACK_OPENCV_DNN=1)
		target_link_libraries(TestObjectDetectorDNN PRIVATE ${OpenCV_LIBS})
		add_test(NAME ObjectDetectorDNN COMMAND TestObjectDetectorDNN)
	endif()
endif()

# --- Install ----------------------------------------------------------------
include(GNUInstallDirs)
if(APPLE)
	if(SWISTRACK_BUILD_GUI)
		install(TARGETS SwisTrack BUNDLE DESTINATION .)
	endif()
	if(SWISTRACK_BUILD_BATCH)
		install(TARGETS SwisTrack-batch RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
		install(DIRECTORY ${SWISTRACK_RUNTIME_DIR}/Components DESTINATION ${CMAKE_INSTALL_DATADIR}/swistrack)
		install(FILES ${SWISTRACK_RUNTIME_DIR}/default.swistrack DESTINATION ${CMAKE_INSTALL_DATADIR}/swistrack)
	endif()
elseif(WIN32)
	set(_targets)
	if(SWISTRACK_BUILD_GUI)
		list(APPEND _targets SwisTrack)
	endif()
	if(SWISTRACK_BUILD_BATCH)
		list(APPEND _targets SwisTrack-batch)
	endif()
	install(TARGETS ${_targets} RUNTIME DESTINATION .)
	install(DIRECTORY ${SWISTRACK_RUNTIME_DIR}/Components DESTINATION .)
	install(FILES ${SWISTRACK_RUNTIME_DIR}/default.swistrack DESTINATION .)
else()
	set(_targets)
	if(SWISTRACK_BUILD_GUI)
		list(APPEND _targets SwisTrack)
	endif()
	if(SWISTRACK_BUILD_BATCH)
		list(APPEND _targets SwisTrack-batch)
	endif()
	install(TARGETS ${_targets} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
	install(DIRECTORY ${SWISTRACK_RUNTIME_DIR}/Components DESTINATION ${CMAKE_INSTALL_DATADIR}/swistrack)
	install(FILES ${SWISTRACK_RUNTIME_DIR}/default.swistrack DESTINATION ${CMAKE_INSTALL_DATADIR}/swistrack)
endif()

# --- Tracking benchmark tools (synthetic scenarios, evaluation) ---------------
option(SWISTRACK_BUILD_BENCHMARK "Build the tracking benchmark tools (swistrack-synth, swistrack-eval, swistrack-reid)" ON)
if(SWISTRACK_BUILD_BENCHMARK)
	add_executable(swistrack-synth Code/tools/SyntheticScenario.cpp)
	target_include_directories(swistrack-synth SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(swistrack-synth PRIVATE ${OpenCV_LIBS})

	# Evaluation (no OpenCV / wxWidgets dependency)
	add_executable(swistrack-eval Code/tools/EvaluateTracking.cpp Code/tools/TrackingMetrics.cpp Code/core/LinearAssignment.cpp)
	target_include_directories(swistrack-eval PRIVATE Code/core Code/tools)

	# Identity recovery from appearance (offline)
	add_executable(swistrack-reid Code/tools/ReIdentify.cpp Code/core/IdentityRecovery.cpp Code/core/LinearAssignment.cpp)
	target_include_directories(swistrack-reid PRIVATE Code/core)
	target_include_directories(swistrack-reid SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(swistrack-reid PRIVATE opencv_core)
	install(TARGETS swistrack-reid RUNTIME DESTINATION $<IF:$<BOOL:${WIN32}>,.,${CMAKE_INSTALL_BINDIR}>)
	if(SWISTRACK_BUILD_TESTS)
		add_executable(TestTrackingMetrics Code/tests/TestTrackingMetrics.cpp Code/tools/TrackingMetrics.cpp Code/core/LinearAssignment.cpp)
		target_include_directories(TestTrackingMetrics PRIVATE Code/core Code/tools)
		add_test(NAME TrackingMetrics COMMAND TestTrackingMetrics)
	endif()

	# End-to-end: generate a short scenario, track it with SwisTrack-batch, evaluate
	if(SWISTRACK_BUILD_TESTS AND SWISTRACK_BUILD_BATCH)
		add_test(NAME BenchmarkEndToEnd
			COMMAND ${CMAKE_COMMAND}
				-DSYNTH=$<TARGET_FILE:swistrack-synth>
				-DBATCH=$<TARGET_FILE:SwisTrack-batch>
				-DEVAL=$<TARGET_FILE:swistrack-eval>
				-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/benchmark-e2e
				-P ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/EndToEndTest.cmake)
	endif()
endif()

# --- Multi-camera 3D tracking (swistrack-3d) ----------------------------------
option(SWISTRACK_BUILD_3D "Build the multi-camera 3D tracking tool (swistrack-3d)" ON)
if(SWISTRACK_BUILD_3D)
	set(SWISTRACK_3D_SOURCES Code/core/MultiViewGeometry.cpp Code/core/MultiObjectTracker.cpp Code/core/LinearAssignment.cpp)
	add_executable(swistrack-3d Code/tools/Track3D.cpp ${SWISTRACK_3D_SOURCES})
	target_include_directories(swistrack-3d PRIVATE Code/core)
	target_include_directories(swistrack-3d SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(swistrack-3d PRIVATE ${OpenCV_LIBS})
	install(TARGETS swistrack-3d RUNTIME DESTINATION $<IF:$<BOOL:${WIN32}>,.,${CMAKE_INSTALL_BINDIR}>)
	if(SWISTRACK_BUILD_TESTS)
		add_executable(TestMultiViewGeometry Code/tests/TestMultiViewGeometry.cpp ${SWISTRACK_3D_SOURCES})
		target_include_directories(TestMultiViewGeometry PRIVATE Code/core)
		target_include_directories(TestMultiViewGeometry SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
		target_link_libraries(TestMultiViewGeometry PRIVATE ${OpenCV_LIBS})
		add_test(NAME MultiViewGeometry COMMAND TestMultiViewGeometry)
	endif()
endif()
