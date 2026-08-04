#include <iostream>
#include <onnxruntime_cxx_api.h>

int main(int argc, char **argv)
{
	if (argc < 2) return 1;

	Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "inspect");
	Ort::SessionOptions options;
	Ort::Session session(env, argv[1], options);
	Ort::AllocatorWithDefaultOptions allocator;

	for (size_t i = 0; i < session.GetInputCount(); i++) {
		auto name = session.GetInputNameAllocated(i, allocator);
		std::cout << i << ": " << name.get() << std::endl;
	}
	for (size_t i = 0; i < session.GetOutputCount(); i++) {
		auto name = session.GetOutputNameAllocated(i, allocator);
		std::cout << "OUTPUT " << i << ": " << name.get() << std::endl;
	}

	return 0;
}
