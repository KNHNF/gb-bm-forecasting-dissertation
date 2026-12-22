#include <array>
#include <cassert>
#include <cstdint>

struct SettlementPeriod {
    std::int64_t delivery_date;
    std::int32_t period;
    std::int64_t cost_gbp_pence;
};

int main() {
    constexpr std::array fixture{
        SettlementPeriod{20260912, 1, 150},
        SettlementPeriod{20260912, 2, -50},
    };

    std::int64_t total = 0;
    for (const auto& period : fixture) {
        total += period.cost_gbp_pence;
    }

    assert(total == 100);
}
