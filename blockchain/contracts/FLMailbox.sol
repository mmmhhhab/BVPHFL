// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title FLMailbox
 * @notice On-chain mailbox for Federated Learning.
 * - postUpdate/getUpdate store metadata (digest + uri) for (roundId, fromId, toId).
 * - arriveBarrier/getBarrier provide a simple on-chain barrier per round.
 */
contract FLMailbox {
    struct Update { bytes32 digest; string uri; bool exists; }
    mapping(uint256 => mapping(uint256 => mapping(uint256 => Update))) internal updates;

    event UpdatePosted(uint256 indexed roundId, uint256 indexed fromId, uint256 indexed toId, bytes32 digest, string uri);

    mapping(uint256 => uint256) internal barrierCount;
    mapping(uint256 => bool) internal barrierReleased;
    event BarrierArrived(uint256 indexed roundId, uint256 count, uint256 total);
    event BarrierReleased(uint256 indexed roundId);

    function postUpdate(uint256 roundId, uint256 fromId, uint256 toId, bytes32 digest, string calldata uri) external {
        updates[roundId][fromId][toId] = Update({ digest: digest, uri: uri, exists: true });
        emit UpdatePosted(roundId, fromId, toId, digest, uri);
    }

    function getUpdate(uint256 roundId, uint256 fromId, uint256 toId) external view returns (bytes32 digest, string memory uri, bool exists) {
        Update storage u = updates[roundId][fromId][toId];
        return (u.digest, u.uri, u.exists);
    }

    function arriveBarrier(uint256 roundId, uint256 total) external {
        if (!barrierReleased[roundId]) {
            barrierCount[roundId] += 1;
            emit BarrierArrived(roundId, barrierCount[roundId], total);
            if (barrierCount[roundId] >= total) {
                barrierReleased[roundId] = true;
                emit BarrierReleased(roundId);
            }
        }
    }

    function getBarrier(uint256 roundId) external view returns (uint256 count, bool released) {
        return (barrierCount[roundId], barrierReleased[roundId]);
    }
}
