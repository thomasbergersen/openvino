// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/paddle/node_context.hpp"
#include "openvino/opsets/opset6.hpp"

namespace ov {
namespace frontend {
namespace paddle {
namespace op {
NamedOutputs shape(const NodeContext& node) {
    auto data = node.get_input("Input");
    auto output_type = element::i32;
    const auto output_info = node.get_output_port_infos("Out");
    if (!output_info.empty() && output_info[0].first == element::i64) {
        output_type = element::i64;
    }
    auto shape_node = std::make_shared<ov::opset6::ShapeOf>(data, output_type);
    return node.default_single_output_mapping({shape_node}, {"Out"});
}

}  // namespace op
}  // namespace paddle
}  // namespace frontend
}  // namespace ov
